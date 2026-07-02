import sys
import os
import time
import torch
import torch.nn as nn
from torchvision import models, transforms
from PIL import Image

def load_model(model_path):
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    model = models.mobilenet_v3_small(weights=None)
    num_ftrs = model.classifier[3].in_features
    model.classifier[3] = nn.Linear(num_ftrs, 2)
    
    if os.path.exists(model_path):
        model.load_state_dict(torch.load(model_path, map_location=device))
    else:
        print(f"Warning: {model_path} not found. Running with untrained weights for demonstration.")
        
    model = model.to(device)
    model.eval()
    return model, device

def predict(image_path, model_path='model.pth'):
    if not os.path.exists(image_path):
        print(f"Error: Image {image_path} not found.")
        sys.exit(1)

    start_time = time.time()
    model, device = load_model(model_path)
    
    transform = transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    image = Image.open(image_path).convert('RGB')
    input_tensor = transform(image).unsqueeze(0).to(device)

    with torch.no_grad():
        output = model(input_tensor)
        probabilities = torch.nn.functional.softmax(output[0], dim=0)
        
    # 'real' is index 0, 'screen' is index 1
    # We want a number from 0 to 1 where 0 = real, 1 = screen
    screen_prob = probabilities[1].item()
    
    latency = (time.time() - start_time) * 1000
    print(f"{screen_prob:.2f}")
    # print(f"Latency: {latency:.2f} ms") # Uncomment to see latency

if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("Usage: python predict.py <path_to_image>")
        sys.exit(1)
        
    predict(sys.argv[1])
