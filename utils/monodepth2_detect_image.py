from PIL import Image
import torch
from torchvision import transforms
from monodepth2 import networks

def detect_monodepth2_with_loaded_model(input_image, model):
    original_width, original_height = input_image.size

    feed_height = model['height']
    feed_width = model['width']
    input_image_resized = input_image.resize((feed_width, feed_height), Image.LANCZOS)

    input_image_pytorch = transforms.ToTensor()(input_image_resized).unsqueeze(0)

    with torch.no_grad():
        features = model['encoder'](input_image_pytorch)
        outputs = model['depth_decoder'](features)

    disp = outputs[("disp", 0)]

    disp_resized = torch.nn.functional.interpolate(disp,
        (original_height, original_width), mode="bilinear", align_corners=False)

    # Saving colormapped depth image
    return disp_resized.squeeze().cpu().numpy()

class Monodepth2Detector:
    def __init__(self, model_name='mono_640x192'):
        self.model = self.load_model(model_name)

    def load_model(self, model_name):
        encoder_path = f"monodepth2_data/{model_name}/encoder.pth"
        depth_decoder_path = f"monodepth2_data/{model_name}/depth.pth"

        encoder = networks.ResnetEncoder(18, False)
        depth_decoder = networks.DepthDecoder(num_ch_enc=encoder.num_ch_enc, scales=range(4))

        loaded_dict_enc = torch.load(encoder_path, map_location='cpu')
        filtered_dict_enc = {k: v for k, v in loaded_dict_enc.items() if k in encoder.state_dict()}
        encoder.load_state_dict(filtered_dict_enc)

        loaded_dict = torch.load(depth_decoder_path, map_location='cpu')
        depth_decoder.load_state_dict(loaded_dict)

        encoder.eval()
        depth_decoder.eval()

        return {'encoder': encoder, 'depth_decoder': depth_decoder, 'height': loaded_dict_enc['height'], 'width': loaded_dict_enc['width']}

    def detect(self, input_image):
        return detect_monodepth2_with_loaded_model(input_image, self.model)