# Copyright 2026 The Waymo Open Dataset Authors.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ==============================================================================
"""Tests for waymo_open_dataset.utils.frame_utils."""

import zlib

import tensorflow as tf

from waymo_open_dataset import dataset_pb2
from waymo_open_dataset.utils import frame_utils


class FrameUtilsTest(tf.test.TestCase):

  def test_parse_range_image_and_camera_projection(self):
    shape = dataset_pb2.MatrixShape(dims=[1])
    range_images = [
        dataset_pb2.MatrixFloat(data=[1.5], shape=shape),
        dataset_pb2.MatrixFloat(data=[2.5], shape=shape),
    ]
    projections = [
        dataset_pb2.MatrixInt32(data=[11], shape=shape),
        dataset_pb2.MatrixInt32(data=[12], shape=shape),
    ]
    labels = [
        dataset_pb2.MatrixInt32(data=[21], shape=shape),
        dataset_pb2.MatrixInt32(data=[22], shape=shape),
    ]
    pose = dataset_pb2.MatrixFloat(data=[3.5], shape=shape)
    frame = dataset_pb2.Frame()
    laser = frame.lasers.add(name=dataset_pb2.LaserName.TOP)
    laser.ri_return1.range_image_pose_compressed = zlib.compress(
        pose.SerializeToString()
    )
    for lidar_return, range_image, projection, label in zip(
        (laser.ri_return1, laser.ri_return2), range_images, projections, labels
    ):
      lidar_return.range_image_compressed = zlib.compress(
          range_image.SerializeToString()
      )
      lidar_return.camera_projection_compressed = zlib.compress(
          projection.SerializeToString()
      )
      lidar_return.segmentation_label_compressed = zlib.compress(
          label.SerializeToString()
      )

    parsed_ranges, parsed_projections, parsed_labels, parsed_pose = (
        frame_utils.parse_range_image_and_camera_projection(frame)
    )

    self.assertEqual(parsed_ranges, {laser.name: range_images})
    self.assertEqual(parsed_projections, {laser.name: projections})
    self.assertEqual(parsed_labels, {laser.name: labels})
    self.assertEqual(parsed_pose, pose)


if __name__ == '__main__':
  tf.test.main()
