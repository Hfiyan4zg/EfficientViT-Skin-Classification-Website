
from fastapi import FastAPI, File, UploadFile
from fastapi.responses import JSONResponse
import torch
from torchvision import transforms
from PIL import Image
import timm


from fastapi.middleware.cors import CORSMiddleware
app = FastAPI()
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
image_size = 224
model_path = "./effvit_m1_data_autoimun_224_2000_701515_pat5epc20_sm0.05_batch64_lrinit0.003_lrmin1e-06.pth"
class_names = ["Lichen", "Lupus", "Normal", "Psoriasis", "Vitiligo"]

transform_test = transforms.Compose([
    transforms.Resize((image_size, image_size)),
    transforms.ToTensor(),
    transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
])

model = timm.create_model("efficientvit_m1.r224_in1k", pretrained=False, num_classes=len(class_names))
checkpoint = torch.load(model_path, map_location=device)
model.load_state_dict(checkpoint['model_state_dict'])
model.to(device)
model.eval()

def process_image_pil(image_pil):
    image = transform_test(image_pil).unsqueeze(0)
    return image

@app.post("/predict")
async def predict(file: UploadFile = File(...)):
    image_pil = Image.open(file.file).convert('RGB')
    image = process_image_pil(image_pil).to(device)
    with torch.no_grad():
        outputs = model(image)
        _, preds = torch.max(outputs, 1)
        prob = torch.nn.functional.softmax(outputs, dim=1).max().item()
    predicted_class = class_names[preds.item()]
    return JSONResponse({
        "predicted_class": predicted_class,
        "confidence": round(prob, 4)
    })
