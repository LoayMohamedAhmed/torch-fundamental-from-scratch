from PIL import Image
from torchvision import transforms
import requests
from io import BytesIO

def read_online(url,device):

    # Download image
    response = requests.get(url)
    img = Image.open(BytesIO(response.content)).convert("RGB")

    # Convert to tensor
    transform = transforms.Compose([
        transforms.Resize((32, 32)),
        transforms.ToTensor(),
        transforms.Normalize(
            mean=(0.4915, 0.4824, 0.4469),
            std=(0.2469, 0.2433, 0.2615)
        )
    ])

    tensor = transform(img).unsqueeze(0).to(device)

    return tensor

def IOU(b1,b2):
    pass