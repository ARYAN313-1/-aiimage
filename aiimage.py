# from diffusers import StableDiffusionPipeline
# import torch

# pipe = StableDiffusionPipeline.from_pretrained("CompVis/stable-diffusion-v1-4", torch_dtype=torch.float16)
# pipe = pipe.to("cuda" if torch.cuda.is_available() else "cpu")

# # Define your prompt
# prompt = "a bike on racing track"

# # Generate the image
# image = pipe(prompt).images[0]

# # Save the image
# image.save("generated_image.png")

# # Show the image (optional)
# image.show()


import torch
from diffusers import StableDiffusionPipeline
import matplotlib.pyplot as plt

def load_stable_diffusion():
    pipe = StableDiffusionPipeline.from_pretrained("runwayml/stable-diffusion-v1-5")
    device = "cuba" if torch.cuda.is_available() else "cpu"
    pipe.to(device)
    return pipe
stable_diffusion = load_stable_diffusion()
def generate_image(prompt, width=1024, height=1024):
    image = stable_diffusion(prompt, width=width, height=height).images[0]
    return image
#"Car professional picture on racing track"
prompt = input("Which type of image you want to generate")
img = generate_image(prompt)
plt.imshow(img)
plt.axis("off")
plt.show()