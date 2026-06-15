import gradio as gr                        # the web interface library
import torch                               # PyTorch brain
import torchvision.models as models        # ResNet50
import torchvision.transforms as transforms # image preprocessing
from PIL import Image                      # opens image files
import urllib.request                      # downloads labels
import json                                # reads labels file

#---- Load labels ----
# same as recogniser.py — downloads 1000 category names
url = ("https://raw.githubusercontent.com/"
       "anishathalye/imagenet-simple-labels/"
       "master/imagenet-simple-labels.json")
try:
    with urllib.request.urlopen(url) as response:
        labels = json.loads(response.read().decode())
except Exception:
    labels = [f"Category {i}" for i in range(1000)]

#---- Load model ----
# loaded ONCE when app starts, not every prediction
# this is important — loading every time would be very slow
print("Loading ResNet50 model...")
model = models.resnet50(weights=models.ResNet50_Weights.DEFAULT)
model.eval()
print("Model ready!")

#---- Preprocessing pipeline ----
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(
        mean=[0.485, 0.456, 0.406],
        std=[0.229, 0.224, 0.225]
    )
])

#---- Certainty level ----
def get_certainty(score):
    if score >= 70:
        return "VERY CONFIDENT"
    elif score >= 40:
        return "CONFIDENT"
    elif score >= 20:
        return "UNCERTAIN"
    else:
        return "GUESSING"

#---- Main prediction function -----
# Gradio calls this function automatically
# when the user uploads an image and clicks Submit
# img = PIL Image object — Gradio passes it directly
def predict(img):

    #---- Check if image was uploaded ----
    if img is None:
        return "Please upload an image first.", {}

    #---- Preprocess ----
    # convert PIL image to tensor
    # same pipeline as recogniser.py
    img_tensor = transform(img).unsqueeze(0)

    #------ Run through model --
    with torch.no_grad():
        output = model(img_tensor)

    #---- Convert to percentages ----
    probabilities = torch.nn.functional.softmax(
        output[0], dim=0
    )

    #---- Get top 5 -----
    top5_prob, top5_idx = torch.topk(probabilities, 5)

    #--- Build results dictionary ----
    # Gradio Label component expects a dictionary
    # format: {"category name": confidence_value}
    # e.g. {"golden retriever": 0.913, "labrador": 0.062}
    results = {}
    output_text = ""

    for i in range(5):
        label     = labels[top5_idx[i].item()]
        prob      = top5_prob[i].item()         # keep as 0-1 for Gradio
        prob_pct  = round(prob * 100, 1)        # percentage for text
        certainty = get_certainty(prob_pct)
        results[label] = float(prob)            # Gradio needs float

        medal = ["1.", "2.", "3.", "4.", "5."][i]
        output_text += (f"{medal} {label} — "
                       f"{prob_pct}% [{certainty}]\n")

    return output_text, results

#---- Build the Gradio interface ----
# gr.Blocks() lets us design the layout ourselves
# think of it like building a webpage with Python
with gr.Blocks(title="AI Image Recogniser") as app:

    #----- Title and description --
    gr.Markdown("""
    # AI Image Recognition; Object Identifier
    Upload any image and the AI will identify
    what is in it using ResNet50, a neural
    network trained on 1.2 million photos.
    """)

    #---- Layout — two columns side by side ----
    with gr.Row():

        # left column : image upload
        with gr.Column():
            gr.Markdown("### Upload Your Image")
            image_input = gr.Image(
                type="pil",         # give us PIL Image directly
                label="Upload Image Here"
            )
            submit_btn = gr.Button(
                "Analyse Image",
                variant="primary"   # makes button green/bold
            )

        # right column : results
        with gr.Column():
            gr.Markdown("### Results")
            text_output = gr.Textbox(
                label="Top 5 Predictions",
                lines=8             # show 8 lines of text
            )
            label_output = gr.Label(
                label="Confidence Chart",
                num_top_classes=5   # show top 5 as bar chart
            )

    #---- Examples section ----
    # shows example images the user can click to test
    gr.Markdown("### Test with Example Images")
    gr.Examples(
        examples=[
            ["test_image.png"],
            ["real_image.jpg"]
        ],
        inputs=image_input
    )

    #---- Connect button to function ----
    # when submit_btn is clicked:
    # inputs  = image_input (what the user uploaded)
    # outputs = text_output AND label_output (both results)
    submit_btn.click(
        fn=predict,
        inputs=image_input,
        outputs=[text_output, label_output]
    )

#---- Launch the app ----
# share=False = only available on YOUR computer
# opens automatically in your default browser
# running at http://127.0.0.1:7860
if __name__ == "__main__":
    app.launch(share=True)