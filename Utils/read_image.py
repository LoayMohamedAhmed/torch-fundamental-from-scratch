from PIL import Image
from torchvision import transforms
import requests
from io import BytesIO

def read_online(url):

    # Download image
    response = requests.get(url)
    img = Image.open(BytesIO(response.content)).convert("RGB")

    # Convert to tensor
    transform = transforms.ToTensor()

    return transform(img)