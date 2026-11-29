"""ROS 2 input and output for continuous CPU visual relocalization."""
from collections import deque
import json
import math
from pathlib import Path
from threading import Condition, Thread
from time import monotonic

import cv2
from geometry_msgs.msg import PoseStamped
import message_filters
from nav_msgs.msg import Odometry
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, TransformException, TransformListener
import torch

from core import compose, independent_view, inverse
from eigenplaces_model import EigenPlaces, describe_rgb
from local_orb import LocalOrbIndex
from lock_policy import wrap
from map_folder import MapFolder
from native_bridge import NativeGeometry
from visual_relocalizer import Query, VisualRelocalizer, configure_geometry, load_gallery


ROOT = Path(__file__).resolve().parent


def stamp_ns(stamp):
    return stamp.sec * 1_000_000_000 + stamp.nanosec


def yaw_of(quaternion):
    q = quaternion
    return math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))


def optical_matrix(transform):
    q = transform.rotation
    values = np.array([q.x, q.y, q.z, q.w])
    norm = np.linalg.norm(values)
    if not np.isfinite(norm) or norm < 1e-8:
        raise ValueError("invalid camera quaternion")
    x, y, z, w = values/norm
    matrix = np.eye(4)
    matrix[:3, :3] = [
        [1-2*(y*y+z*z), 2*(x*y-z*w), 2*(x*z+y*w)],
        [2*(x*y+z*w), 1-2*(x*x+z*z), 2*(y*z-x*w)],
        [2*(x*z-y*w), 2*(y*z+x*w), 1-2*(x*x+y*y)],
    ]
    matrix[:3, 3] = [transform.translation.x, transform.translation.y, transform.translation.z]
    if not np.isfinite(matrix).all():
        raise ValueError("invalid camera extrinsic")
    return matrix


def odom_at(samples, stamp):
    left = None
    for right in samples:
        if right[0] >= stamp:
            if left is None or right[0]-left[0] > 200_000_000:
                nearest = right if left is None else min((left, right), key=lambda entry: abs(entry[0]-stamp))
                return nearest[1] if abs(nearest[0]-stamp) <= 80_000_000 else None
            a, b = left[1], right[1]
            t = (stamp-left[0])/(right[0]-left[0])
            return a[0]+t*(b[0]-a[0]), a[1]+t*(b[1]-a[1]), wrap(a[2]+t*wrap(b[2]-a[2]))
        left = right
    return left[1] if left is not None and stamp-left[0] <= 80_000_000 else None


def decode_color(msg):
    encodings = {"rgb8": (3, cv2.COLOR_RGB2BGR), "bgr8": (3, None),
                 "rgba8": (4, cv2.COLOR_RGBA2BGR), "bgra8": (4, cv2.COLOR_BGRA2BGR)}
    if msg.encoding not in encodings:
        raise ValueError(f"unsupported color encoding {msg.encoding}")
    channels, conversion = encodings[msg.encoding]
    raw = np.ndarray((msg.height, msg.width, channels), dtype=np.uint8, buffer=bytes(msg.data),
                     strides=(msg.step, channels, 1))
    return cv2.cvtColor(raw, conversion) if conversion is not None else np.ascontiguousarray(raw)


def decode_depth(msg):
    if msg.encoding not in ("16UC1", "32FC1", "mono16"):
        raise ValueError(f"unsupported depth encoding {msg.encoding}")
    is_meters = msg.encoding == "32FC1"
    dtype = np.dtype((">" if msg.is_bigendian else "<") + ("f4" if is_meters else "u2"))
    image = np.ndarray((msg.height, msg.width), dtype=dtype, buffer=bytes(msg.data),
                       strides=(msg.step, dtype.itemsize))
    if is_meters:
        valid = np.isfinite(image) & (image > 0.) & (image <= 65.535)
        return np.rint(np.where(valid, image, 0.)*1000.).astype(np.uint16)
    return np.ascontiguousarray(image, dtype=np.uint16)


class ActiveReloc(Node):
    def __init__(self):
        super().__init__("active_reloc")
        declare = self.declare_parameter
        path = declare("reference_map", "").value
        if not path:
            raise ValueError("Set -p reference_map:=/path/to/current/S1")
        self.reference = MapFolder(str(Path(path).expanduser().resolve(strict=True)))
        self.gallery = load_gallery(self.reference)
        self.frame_age = declare("max_capture_age_s", .9).value
        self.recovery_after_misses = declare("recovery_after_misses", 3).value
        timeout = declare("registration_timeout_s", 15.).value
        threads = declare("torch_cpu_threads", 2).value
        if (threads < 1 or self.recovery_after_misses < 1 or not math.isfinite(timeout)
                or timeout <= 0 or not math.isfinite(self.frame_age) or self.frame_age <= 0):
            raise ValueError("thread count, recovery threshold, timeout and frame age must be positive")
        self.base_frame = declare("base_frame", "base_link").value
        self.odom_frame = declare("odom_frame", "odom").value
        self.ref_frame = declare("reference_frame", "ref_map").value
        torch.set_num_threads(threads)
        cv2.setNumThreads(1)
        weights = declare("eigen_weights", str(ROOT/"weights/eigenplaces.pth")).value
        self.model = EigenPlaces().eval()
        self.model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True), strict=True)
        warm = self.reference.image(self.reference.ids[0])
        if warm is None:
            raise ValueError("S1 reference color frame not readable")
        describe_rgb(self.model, cv2.cvtColor(warm, cv2.COLOR_BGR2RGB), "cpu")
        self.local_index = LocalOrbIndex(self.reference) if declare("enable_local_orb", True).value else None
        settings = declare("geometry_parameters", str(ROOT/"geometry.json")).value
        native = declare("native_binary", str(ROOT/"build/active_reloc_geometry")).value
        metric = declare("metric_binary", str(ROOT/"build/active_reloc_metric")).value
        self.geometry = configure_geometry(NativeGeometry(native, self.reference, settings, timeout))
        self.metric = (configure_geometry(NativeGeometry(metric, self.reference, settings, timeout))
                       if declare("enable_depth_recovery", True).value else None)
        log_path = declare("status_log", str(Path.home()/".ros/new_visual_reloc.jsonl")).value
        self.log = None
        if log_path:
            path = Path(log_path).expanduser()
            path.parent.mkdir(parents=True, exist_ok=True)
            self.log = path.open("a", encoding="utf-8", buffering=1)

        self.condition = Condition()
        self.shutdown = False
        self.generation = 0
        self.started = self.started_stamp = self.latest = self.last_stamp = self.camera_info = None
        self.odom = deque(maxlen=400)
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.create_subscription(CameraInfo, declare("camera_info_topic", "/camera/color/camera_info").value,
                                 self.on_camera_info, qos_profile_sensor_data)
        self.create_subscription(Odometry, declare("odom_topic", "/odom").value,
                                 self.on_odom, qos_profile_sensor_data)
        self.rgb = message_filters.Subscriber(self, Image, declare("rgb_topic", "/camera/color/image_raw").value,
                                              qos_profile=qos_profile_sensor_data)
        self.depth = message_filters.Subscriber(self, Image, declare("depth_topic", "/camera/depth/image_raw").value,
                                                qos_profile=qos_profile_sensor_data)
        self.sync = message_filters.ApproximateTimeSynchronizer(
            [self.rgb, self.depth], queue_size=5, slop=declare("rgb_depth_slop_s", .035).value)
        self.sync.registerCallback(self.on_rgbd)
        self.status = self.create_publisher(String, "~/status", 10)
        self.pose = self.create_publisher(PoseStamped, "~/pose", 10)
        self.refined_pose = self.create_publisher(PoseStamped, "~/refined_pose", 10)
        self.hint = self.create_publisher(PoseStamped, "~/next_view", 10)
        self.create_service(Trigger, "~/start", self.start)
        self.create_service(Trigger, "~/stop", self.stop)
        self.thread = Thread(target=self.work, name="visual-relocalization")
        self.thread.start()
        self.get_logger().info(f"Ready. Call /{self.get_name()}/start.")

    def on_camera_info(self, msg):
        with self.condition:
            self.camera_info = msg

    def on_odom(self, msg):
        if msg.header.frame_id != self.odom_frame or msg.child_frame_id != self.base_frame:
            return
        stamp = stamp_ns(msg.header.stamp)
        p = msg.pose.pose
        pose = p.position.x, p.position.y, yaw_of(p.orientation)
        if all(map(math.isfinite, pose)):
            with self.condition:
                if not self.odom or stamp > self.odom[-1][0]:
                    self.odom.append((stamp, pose))

    def on_rgbd(self, color, depth):
        stamp = stamp_ns(color.header.stamp)
        with self.condition:
            if self.started is None or self.camera_info is None or stamp < self.started_stamp:
                return
            if self.last_stamp is not None and stamp <= self.last_stamp:
                return
            self.last_stamp = stamp
            self.latest = (self.generation, color, depth, self.camera_info)
            self.condition.notify()

    def start(self, request, response):
        with self.condition:
            if self.camera_info is None or not self.odom:
                response.message = "Awaiting camera info and odometry"
                return response
            self.generation += 1
            self.started = monotonic()
            self.started_stamp = self.get_clock().now().nanoseconds
            self.latest = self.last_stamp = None
            self.emit(dict(stage="started", session=self.generation, elapsed_s=0.))
        response.success, response.message = True, "Visual relocalization started"
        return response

    def stop(self, request, response):
        with self.condition:
            session = self.generation
            self.generation += 1
            self.started = self.latest = None
            self.emit(dict(stage="stopped", session=session))
        response.success, response.message = True, "Visual relocalization stopped"
        return response

    def camera(self, info, color, depth):
        frame = color.header.frame_id
        if not frame or frame != depth.header.frame_id or frame != info.header.frame_id:
            raise ValueError("RGB, aligned depth and CameraInfo must share the color optical frame")
        size = color.width, color.height
        if size != (depth.width, depth.height) or size != (info.width, info.height):
            raise ValueError("RGB, depth and CameraInfo sizes disagree")
        intrinsics = info.k[0], info.k[4], info.k[2], info.k[5]
        if not all(map(math.isfinite, intrinsics)) or min(intrinsics[:2]) <= 0:
            raise ValueError("camera intrinsics unavailable")
        tf = self.tf.lookup_transform(self.base_frame, frame, Time.from_msg(color.header.stamp))
        return intrinsics, optical_matrix(tf.transform)

    def publish_pose(self, publisher, frame, pose, stamp):
        msg = PoseStamped()
        msg.header.frame_id, msg.header.stamp = frame, stamp
        msg.pose.position.x, msg.pose.position.y = map(float, pose[:2])
        msg.pose.orientation.z = math.sin(pose[2]/2.)
        msg.pose.orientation.w = math.cos(pose[2]/2.)
        publisher.publish(msg)

    def emit(self, row):
        status = String(data=json.dumps(row, ensure_ascii=False, allow_nan=False))
        self.status.publish(status)
        if self.log is not None:
            try:
                self.log.write(status.data+"\n")
            except OSError as exc:
                self.get_logger().warning(f"Cannot write status log: {exc}", throttle_duration_sec=2.)

    def is_current(self, generation):
        with self.condition:
            return self.generation == generation and self.started is not None and not self.shutdown

    def work(self):
        engine = None
        sequence, active_generation = 1, None
        while True:
            with self.condition:
                self.condition.wait_for(lambda: self.shutdown or self.latest is not None)
                if self.shutdown:
                    return
                generation, color, depth, info = self.latest
                self.latest = None
                started = self.started
                odometry = tuple(self.odom)
            if started is None:
                continue

            stamp = stamp_ns(color.header.stamp)
            age = (self.get_clock().now().nanoseconds-stamp)/1e9
            odom = odom_at(odometry, stamp)
            if age < -.10 or age > self.frame_age or odom is None:
                self.get_logger().warning("Awaiting fresh RGB-D and synchronized odometry", throttle_duration_sec=2.)
                continue
            if generation != active_generation:
                active_generation, origin = generation, odom
                engine = VisualRelocalizer(self.reference, self.gallery, self.geometry, self.metric,
                                           self.local_index, self.recovery_after_misses)
                views = deque(maxlen=32)
                first_elapsed = None
            offset = compose(inverse(origin), odom)
            now = monotonic()
            while views and now-views[0][0] >= 12.:
                views.popleft()
            if not independent_view(offset, [pose for _, pose in views]):
                continue
            try:
                intrinsics, extrinsic = self.camera(info, color, depth)
                bgr = decode_color(color)
                depth_mm = decode_depth(depth)
                views.append((now, offset))
                query = Query(sequence, stamp, offset, bgr, depth_mm, intrinsics, extrinsic)
                sequence += 1
                descriptor_start = monotonic()
                description = describe_rgb(self.model, cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), "cpu")
                verified_at = monotonic()
                result = engine.process(query, description, lambda: self.is_current(generation))
                completed = monotonic()
                elapsed = completed-started
                with self.condition:
                    if result is None or not self.is_current(generation):
                        continue
                    stage = "observing"
                    if result["first"]:
                        first_elapsed = elapsed
                        stage = "locked"
                        self.publish_pose(self.pose, self.ref_frame, result["pose"], color.header.stamp)
                    elif result["updated"]:
                        stage = "refined"
                        self.publish_pose(self.refined_pose, self.ref_frame, result["pose"], color.header.stamp)
                    elif first_elapsed is None:
                        hint = odom[:2]+(wrap(odom[2]+math.radians(15)),)
                        self.publish_pose(self.hint, self.odom_frame, hint, color.header.stamp)
                    self.emit(dict(**result, stage=stage, session=generation, elapsed_s=elapsed,
                                   first_lock_elapsed_s=first_elapsed,
                                   within_30_s=None if first_elapsed is None else first_elapsed < 30.,
                                   new_frame=query.sequence, frame_stamp_ns=stamp, camera_age_s=age,
                                   descriptor_ms=(verified_at-descriptor_start)*1000,
                                   verify_ms=(completed-verified_at)*1000))
            except (OSError, RuntimeError, ValueError, TransformException) as exc:
                with self.condition:
                    if self.is_current(generation):
                        self.get_logger().warning(str(exc), throttle_duration_sec=2.)
                        self.emit(dict(stage="waiting", reason=str(exc), session=generation))

    def close(self):
        with self.condition:
            self.shutdown = True
            self.condition.notify()
        self.thread.join()
        self.geometry.close()
        if self.metric is not None:
            self.metric.close()
        if self.log is not None:
            self.log.close()


def main():
    rclpy.init()
    node = None
    try:
        node = ActiveReloc()
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        if node is not None:
            node.close()
            node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
