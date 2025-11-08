#!/usr/bin/env python3

# improve the image resolution using super resolution model
import numpy as np
import time
import onnxruntime
from PIL import Image
import torchvision.transforms as transforms

# resize the input image to model's input size (224x224)
img = Image.open('cat_224x224.jpg')
resize = transforms.Resize([224, 224])
img = resize(img)

img_ycbcr = img.convert('YCbCr')
print("type(img_ycbcr):", type(img_ycbcr))
img_y, img_cb, img_cr = img_ycbcr.split()
print("type of img_y, img_cb, img_cr:", type(img_y), type(img_cb), type(img_cr))

to_tensor = transforms.ToTensor()
img_y = to_tensor(img_y)
img_y.unsqueeze_(0)

# create inference session for the model
ort_session = onnxruntime.InferenceSession("super_resolution.onnx",
                                           providers=["CPUExecutionProvider"])
def to_numpy(tensor):
    return tensor.detach().cpu().numpy() if tensor.requires_grad else tensor.cpu().numpy()

ort_inputs = { ort_session.get_inputs()[0].name: to_numpy(img_y) }
start = time.time()
ort_outputs = ort_session.run(None, ort_inputs)
img_out_y = ort_outputs[0]
end = time.time()

print(f"Time consumed by model: {end - start} seconds")

# construct the image from the model's output which is tensor
img_out_y = Image.fromarray(np.uint8((img_out_y[0] * 255.0).clip(0, 255)[0]), mode='L')
final_img = Image.merge(
    "YCbCr", [ img_out_y,
               img_cb.resize(img_out_y.size, Image.BICUBIC),
               img_cr.resize(img_out_y.size, Image.BICUBIC),
              ]).convert("RGB")

# save the image
final_img.save("cat_superres_onnxrt.jpg")

img = transforms.Resize([img_out_y.size[0], img_out_y.size[1]])(img)
img.save("cat_resized_224x224.jpg")
