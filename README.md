# DecodeLabs-Task4-OdinakaRitaNwankwo
# Project 4: AI Image Recognition 🤖📸

## 📌 Overview
This project builds an **AI-powered Image Recognition system** that identifies objects in any photo using **ResNet50**,  a deep neural network pre-trained on 1.2 million images across 1000 categories. It comes in two versions: a terminal-based script and a full web application, demonstrating how the same AI engine can power different interfaces.

---

## 🎯 Goal
Build an image recognition system that:
- Accepts any photo as input
- Runs it through a pre-trained neural network
- Returns the top 5 predicted objects with confidence scores
- Displays results clearly in both terminal and browser interfaces

---

## ✅ Key Requirements Met
- ✔️ Used a pre-trained model (ResNet50; 50-layer neural network)
- ✔️ Performed recognition on real sample inputs
- ✔️ Displayed output clearly in terminal with charts and confidence scores
- ✔️ Built a full web interface using Gradio
- ✔️ Saved results as PNG charts and TXT reports

---

## 🗂️ Two Versions Built

### Version 1 : Terminal App (`Recogniser1.py`)
A command-line tool that analyses images and saves output files automatically.

**Features:**
- Animated analyzing indicator (same as Projects 2 and 3)
- Certainty level indicator (Very Confident / Confident / Uncertain / Guessing)
- Screenshot detector; warns when input is a software UI image
- Analysis timer; shows processing speed in seconds
- Interactive mode; user chooses images at runtime
- Saves PNG chart of results automatically
- Saves TXT report of predictions automatically
- Stays open when double-clicked from File Explorer

### Version 2 : Web App (`RecogniserWebsite.py`)
A browser-based interface built with Gradio. No coding knowledge needed to use it.

**Features:**
- Drag and drop image upload
- Real-time prediction display
- Confidence bar chart rendered in browser
- Example images pre-loaded for quick testing
- Shareable link option (share=True)
- Works on any device on the same network

---

## 🧠 Key Skills Demonstrated
| Skill | How It Was Applied |
|---|---|
| Using AI Libraries | PyTorch, TorchVision, Gradio |
| Understanding Model Outputs | softmax converts 1000 raw scores to percentages |
| Pre-trained Models | ResNet50 loaded with DEFAULT weights |
| Image Preprocessing | Resize, ToTensor, Normalize pipeline |
| Model Evaluation | topk(5) extracts top 5 predictions |
| Web Interface | Gradio Blocks layout with two-column design |
| Model Limitations | Screenshot detector demonstrates awareness |

---

## 🔬 How It Works — The Pipeline

```
INPUT IMAGE
     |
Step 1: Open image, convert to RGB
     |
Step 2: Transform pipeline
   |-- Resize to 224x224 pixels
   |-- Convert pixels to numbers (ToTensor)
   |-- Normalize (balance RGB values)
     |
Step 3: unsqueeze(0) — wrap in batch
   [3, 224, 224] becomes [1, 3, 224, 224]
     |
Step 4: Feed 150,528 numbers through
        50 neural network layers
     |
Step 5: Output = 1000 raw scores
     |
Step 6: Softmax converts to 1000 percentages (sum to 100%)
     |
Step 7: topk(5) selects Top 5 predictions
     |
OUTPUT: Label + Confidence + Certainty Level
```

---

## 🤖 The Model : ResNet50

| Property | Value |
|---|---|
| Architecture | Residual Network (ResNet) |
| Layers | 50 neural network layers |
| Training data | 1.2 million ImageNet photos |
| Categories | 1000 object classes |
| Input size | 224 x 224 pixels |
| Developer | Microsoft Research |

**Why ResNet50?**
- Pre-trained, no training required on our end
- Supports Python 3.14 via PyTorch
- Excellent balance of speed and accuracy
- Industry standard for image classification tasks

---

## 🖥️ Sample Terminal Output

```
==================================================
   AI Image Recognition - Object Identifier
==================================================
ResNet50 loaded! (50-layer neural network ready)
1000 category labels loaded successfully!

-- Choose Recognition Mode --
1. Analyse default images
2. Analyse your own custom image
Enter 1 or 2: 1

==================================================
   Analysing: n8n Screenshot
==================================================
Image loaded!
   Original size: 1619x958 pixels

Note: This image looks like a screenshot.
   ResNet50 was trained on real-world photos.
   Results may be unexpected, this is normal!

Analysis complete!
Time taken: 0.162 seconds

Top Prediction: WEBSITE
   Confidence: 38.2%  [UNCERTAIN]

Full Top 5 Predictions:
--------------------------------------------------
  1. website                   38.2%  [UNCERTAIN]
  2. monitor                    2.7%  [GUESSING]
  3. radio                      1.1%  [GUESSING]
  4. oscilloscope               1.1%  [GUESSING]
  5. CRT screen                 0.9%  [GUESSING]
```

---

## 🌐 Web App Interface

Run `app.py` to launch the browser interface at `http://127.0.0.1:7860`

```
+---------------------------------------------+
|  AI Image Recognition - Object Identifier   |
+------------------+---------------------------+
|  Upload Image    |  Results                  |
|                  |                           |
|  [Drop image     |  1. website - 38.2%      |
|   here or click] |  2. monitor - 2.7%       |
|                  |  3. radio - 1.1%         |
|  [Analyse Image] |                           |
|                  |  [Confidence Chart]       |
+------------------+---------------------------+
|  Examples: [n8n Screenshot]  [Real Photo]   |
+---------------------------------------------+
```

---

## 📊 Result Charts
### n8n Screenshot Analysis
<img width="2082" height="740" alt="n8n_Screenshot_result" src="https://github.com/user-attachments/assets/d1185d4d-b665-43f9-a3dc-dba6387a8d36" />

### Real World Photo Analysis
<img width="1619" height="958" alt="test_image" src="https://github.com/user-attachments/assets/71f43781-80b3-4587-bf0b-dcedaabf5800" />
---

## 💡 Key Findings and Learnings

### What the n8n Screenshot test showed:
The model identified it as "website" with only 38.2% confidence marked as UNCERTAIN.
This is expected and educational, it demonstrates that:
- Pre-trained models work best on real-world photos
- Software UI images are outside the model's training distribution
- Confidence scores tell you HOW reliable a prediction is

### What the Real Photo test showed:
Real-world photos achieve much higher confidence scores typically 70%+, because
ResNet50 was specifically trained on this type of image.

### The most important lesson:
```
High accuracy on training data does not equal good performance on all inputs.
Understanding model limitations is as important as building the model.
```

---

## 🛠️ Tools and Libraries
| Tool | Purpose | Version |
|---|---|---|
| Python | Programming language | 3.14.5 |
| PyTorch | Deep learning framework | 2.12.0 |
| TorchVision | Pre-trained models and transforms | 0.27.0 |
| Gradio | Web interface builder | Latest |
| Pillow (PIL) | Image file handling | 12.2.0 |
| Matplotlib | Chart generation | 3.10.9 |

---

## ▶️ How to Run

### Version 1 : Terminal App

**1. Clone the repository**
```bash
git clone https://github.com/Odicoson/DecodeLabs-Task4-OdinakaRitaNwankwo
cd C:\Users\HomePC\PycharmProjects\Project4
```

**2. Install dependencies**
```bash
pip install torch torchvision pillow matplotlib gradio
```

**3. Add your test images**
```
Place test_image.png and real_image.jpg in the Project4 folder
```

**4. Run the terminal version**
```bash
python Recogniser1.py
```

**5. Choose mode when prompted**
```
Enter 1 to analyse both default images
Enter 2 to analyse your own custom image
```

---

### Version 2 : Web App

**Run the web version**
```bash
python RecogniserWebsite.py
```

**Open your browser at:**
```
http://127.0.0.1:7860
```

**Upload any image and click Analyse Image**

---

## 📁 File Structure
```
Project4/
|-- Recogniser1.py                  (Terminal version)
|-- RecogniserWebsite.py                         (Web browser version)
|-- test_image.png                 (n8n screenshot test image)
|-- real_image.jpg                 (Real world test photo)
|-- n8n_Screenshot_result.png      (Auto-generated chart)
|-- Real_World_Photo_result.png    (Auto-generated chart)
|-- n8n_Screenshot_report.txt      (Auto-generated report)
|-- Real_World_Photo_report.txt    (Auto-generated report)
|-- README.md                      (This file)
```

---

## 🔄 Version Comparison

| Feature | Recogniser.py | RecogniserWebsite.py |
|---|---|---|
| Interface | Terminal | Browser |
| Image input | Filename typed | Drag and drop |
| Output | Printed and saved files | Displayed in browser |
| Charts | Matplotlib PNG | Gradio Label widget |
| Reports | Saves .txt file | Displayed in textbox |
| Screenshot detector | Yes | No |
| Analysis timer | Yes | No |
| Shareable link | No | Yes |
| Best for | GitHub evidence | Live demonstration |

---

## 🌍 Real World Applications
This exact pipeline powers real commercial systems:

| Industry | Application |
|---|---|
| E-commerce | Auto-tag product photos when uploaded |
| Security | Identify objects in CCTV footage |
| Healthcare | Analyse medical scan images |
| Agriculture | Detect diseased crops from drone photos |
| Social Media | Automatic content moderation |

 
Intern
Odinaka Nwankwo
