import os

import PIL
import cv2
import matplotlib
import numpy as np
from PIL import Image

import torch
from matplotlib import cm
from torchvision import transforms
from tqdm import tqdm

from monodepth2 import networks
from monodepth2.utils import download_model_if_doesnt_exist

MODEL_NAME = "mono_640x192"
SOURCE_DIR = r"carla_outputs/2025-07-01-14-43-44/images"
OUTPUT_DIR = r"carla_outputs/2025-07-01-14-43-44/monodepth"

def predict_monodepth2(input_image, model_name):

    download_model_if_doesnt_exist(model_name)
    encoder_path = os.path.join("monodepth2_data", model_name, "encoder.pth")
    depth_decoder_path = os.path.join("monodepth2_data", model_name, "depth.pth")

    # LOADING PRETRAINED MODEL
    encoder = networks.ResnetEncoder(18, False)
    depth_decoder = networks.DepthDecoder(num_ch_enc=encoder.num_ch_enc, scales=range(4))

    loaded_dict_enc = torch.load(encoder_path, map_location='cpu')
    filtered_dict_enc = {k: v for k, v in loaded_dict_enc.items() if k in encoder.state_dict()}
    encoder.load_state_dict(filtered_dict_enc)

    loaded_dict = torch.load(depth_decoder_path, map_location='cpu')
    depth_decoder.load_state_dict(loaded_dict)

    encoder.eval()
    depth_decoder.eval()

    original_width, original_height = input_image.size

    feed_height = loaded_dict_enc['height']
    feed_width = loaded_dict_enc['width']
    input_image_resized = input_image.resize((feed_width, feed_height), Image.LANCZOS)

    input_image_pytorch = transforms.ToTensor()(input_image_resized).unsqueeze(0)

    with torch.no_grad():
        features = encoder(input_image_pytorch)
        outputs = depth_decoder(features)

    disp = outputs[("disp", 0)]

    disp_resized = torch.nn.functional.interpolate(disp,
        (original_height, original_width), mode="bilinear", align_corners=False)

    # Saving colormapped depth image
    return disp_resized.squeeze().cpu().numpy()


def predict_images_monodepth2(input_dir, output_dir, model_name):
    os.makedirs(output_dir, exist_ok=True)

    download_model_if_doesnt_exist(model_name)
    encoder_path = os.path.join("monodepth2_data", model_name, "encoder.pth")
    depth_decoder_path = os.path.join("monodepth2_data", model_name, "depth.pth")

    # LOADING PRETRAINED MODEL
    encoder = networks.ResnetEncoder(18, False)
    depth_decoder = networks.DepthDecoder(num_ch_enc=encoder.num_ch_enc, scales=range(4))

    loaded_dict_enc = torch.load(encoder_path, map_location='cpu')
    filtered_dict_enc = {k: v for k, v in loaded_dict_enc.items() if k in encoder.state_dict()}
    encoder.load_state_dict(filtered_dict_enc)

    loaded_dict = torch.load(depth_decoder_path, map_location='cpu')
    depth_decoder.load_state_dict(loaded_dict)

    encoder.eval()
    depth_decoder.eval()

    dir_files = os.listdir(input_dir)

    for file in tqdm(dir_files):
        try:
            input_image = Image.open(os.path.join(input_dir, file)).convert('RGB')
        except FileNotFoundError:
            continue
        except PIL.UnidentifiedImageError:
            continue

        original_width, original_height = input_image.size

        feed_height = loaded_dict_enc['height']
        feed_width = loaded_dict_enc['width']
        input_image_resized = input_image.resize((feed_width, feed_height), Image.LANCZOS)

        input_image_pytorch = transforms.ToTensor()(input_image_resized).unsqueeze(0)

        with torch.no_grad():
            features = encoder(input_image_pytorch)
            outputs = depth_decoder(features)

        disp = outputs[("disp", 0)]

        disp_resized = torch.nn.functional.interpolate(disp,
                                                       (original_height, original_width), mode="bilinear",
                                                       align_corners=False)

        disp_resized_np = disp_resized.squeeze().cpu().numpy()
        vmax = np.percentile(disp_resized_np, 95)
        normalizer = matplotlib.colors.Normalize(vmin=disp_resized_np.min(), vmax=vmax)
        mapper = cm.ScalarMappable(norm=normalizer, cmap='magma')
        colormapped_im = (mapper.to_rgba(disp_resized_np)[:, :, :3] * 255).astype(np.uint8)
        im = Image.fromarray(colormapped_im)

        name_dest_im = os.path.normpath(os.path.join(output_dir, file))
        im.save(name_dest_im)

if __name__ == "__main__":
    predict_images_monodepth2(SOURCE_DIR, OUTPUT_DIR, MODEL_NAME)