#!/usr/bin/env python3
# -*- coding: utf-8 -*-
# @Time    : 18-5-23 上午11:33
# @Author  : MaybeShewill-CV
# @Site    : https://github.com/MaybeShewill-CV/lanenet-lane-detection
# @File    : test_lanenet.py
# @IDE: PyCharm Community Edition
"""
test LaneNet model on single image
"""
import os.path as ops

import cv2
import tensorflow as tf

import sys
import os

project_path = os.path.abspath(os.path.join(os.path.dirname(__file__), 'lanenet-lane-detection'))
if project_path not in sys.path:
    sys.path.insert(0, project_path)

from lanenet_model import lanenet
from lanenet_model import lanenet_postprocess
from local_utils.config_utils import parse_config_utils
from local_utils.log_util import init_logger

class LaneNetBatchProcessor:
    def __init__(self, weights_path, with_lane_fit=True):
        self.with_lane_fit = with_lane_fit
        self.cfg = parse_config_utils.lanenet_cfg
        self.logger = init_logger.get_logger(log_file_name_prefix='lanenet_test')
        self.input_tensor = tf.placeholder(dtype=tf.float32, shape=[1, 256, 512, 3], name='input_tensor')

        self.net = lanenet.LaneNet(phase='test', cfg=self.cfg)
        self.binary_seg_ret, self.instance_seg_ret = self.net.inference(
            input_tensor=self.input_tensor, name='LaneNet'
        )
        self.postprocessor = lanenet_postprocess.LaneNetPostProcessor(cfg=self.cfg)

        # Session config
        sess_config = tf.ConfigProto()
        sess_config.gpu_options.per_process_gpu_memory_fraction = self.cfg.GPU.GPU_MEMORY_FRACTION
        sess_config.gpu_options.allow_growth = self.cfg.GPU.TF_ALLOW_GROWTH
        sess_config.gpu_options.allocator_type = 'BFC'

        self.sess = tf.Session(config=sess_config)

        # Moving average
        with tf.variable_scope(name_or_scope='moving_avg'):
            variable_averages = tf.train.ExponentialMovingAverage(self.cfg.SOLVER.MOVING_AVE_DECAY)
            variables_to_restore = variable_averages.variables_to_restore()
        saver = tf.train.Saver(variables_to_restore)
        saver.restore(sess=self.sess, save_path=weights_path)

    def process_image(self, image_path):
        assert ops.exists(image_path), '{:s} not exist'.format(image_path)

        image = cv2.imread(image_path, cv2.IMREAD_COLOR)
        image_vis = image.copy()
        resized_image = cv2.resize(image, (512, 256), interpolation=cv2.INTER_LINEAR)
        normalized_image = resized_image / 127.5 - 1.0

        binary_seg_image, instance_seg_image = self.sess.run(
            [self.binary_seg_ret, self.instance_seg_ret],
            feed_dict={self.input_tensor: [normalized_image]}
        )

        postprocess_result = self.postprocessor.postprocess(
            binary_seg_result=binary_seg_image[0],
            instance_seg_result=instance_seg_image[0],
            source_image=image_vis,
            with_lane_fit=self.with_lane_fit,
            data_source='tusimple'
        )
        mask_image = postprocess_result['mask_image']
        if image.shape[:2] != mask_image.shape[:2]:
            mask_image = cv2.resize(mask_image, (image.shape[1], image.shape[0]))
        combined = cv2.addWeighted(image, 1.0, mask_image, 1.0, 0)
        return combined

    def close(self):
        self.sess.close()
        tf.reset_default_graph()
        