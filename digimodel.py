import streamlit as st
import torch
import torch.nn as nn
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt


# Model Class
class digitModel(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(28*28, 128),
            nn.ReLU(),

            nn.Linear(128, 64),
            nn.ReLU(),

            nn.Linear(64, 10)
        )

    def forward(self, x):
        return self.net(x)


# Load Model
model = digitModel()
model.load_state_dict(torch.load("digit_model.pth"))
model.eval()


# Streamlit UI
st.title("Handwritten Digit Prediction")

uploaded_file = st.file_uploader(
    "Upload Digit Image",
    type=["png", "jpg", "jpeg"]
)

if uploaded_file is not None:

    image = Image.open(uploaded_file).convert("L")

    st.image(image, caption="Uploaded Image", width=200)

    # Transform
    transform = transforms.Compose([
        transforms.Resize((28, 28)),
        transforms.ToTensor()
    ])

    image_tensor = transform(image)

    image_flat = image_tensor.view(1, -1)

    with torch.no_grad():

        output = model(image_flat)

        prediction = output.argmax(dim=1).item()

    st.success(f"Predicted Digit: {prediction}")

    # Optional colored preview
    fig, ax = plt.subplots()

    ax.imshow(image_tensor.squeeze(), cmap="gray")

    ax.axis("off")

    st.pyplot(fig)