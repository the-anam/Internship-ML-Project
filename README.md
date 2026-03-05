# 🚀 Internship AI Project – Complete System Documentation

**Author:** Anam Alam
**Program:** Machine Learning Internship
**Total Tasks:** 6
**Technologies Used:** Python, PyTorch, OpenCV, Tkinter, NumPy, Pandas

---

# 📌 PROJECT OVERVIEW

This internship project consists of **6 independent Machine Learning systems**, each designed to test different AI concepts including:

* Image Classification
* Object Detection
* Real-Time Computer Vision
* Conditional Logic Systems
* Voice Signal Processing
* GUI Development
* Logging and Data Storage
* Model Training from Scratch

Each task includes:

* Dataset Preparation
* Model Training
* Inference Pipeline
* GUI Interface (except where optional)
* Conditional Logic as required
* Real-time or upload-based testing

---

# 🗂 PROJECT STRUCTURE (HIGH LEVEL)

```
Internship/
│
├── Task1/
├── Task2/
├── Task3/
├── Task4/
├── Task5/
├── Task6/
│
└── mainenv/  (Virtual Environment)
```

Each task folder contains:

* dataset/
* training/
* model/
* gui/
* inference files

---

# 🔹 TASK 1 – CAR COLOUR DETECTION & TRAFFIC MONITORING

## 🎯 Objective

* Detect cars in traffic image
* Classify car color
* Draw:

  * 🔴 Red rectangle → Blue cars
  * 🔵 Blue rectangle → Other cars
* Count:

  * 🚗 Total Cars
  * 👥 Total People
* Display result in GUI

---

## 🧠 What Happens Internally

1. FasterRCNN detects cars & people.
2. Each detected car is cropped.
3. Custom ResNet18 model predicts:

   * `blue_car`
   * `other_car`
4. Boxes drawn accordingly.
5. Counts displayed.
6. User can save result image.

---

## ▶ How To Run

### Step 1: Activate Environment

```
cd Internship
mainenv\Scripts\activate
```

### Step 2: Navigate

```
cd Task1/gui
```

### Step 3: Run GUI

```
python app.py
```

### Step 4: Use Interface

* Click **Upload Image**
* Select image from:

  ```
  Task1/dataset/test/
  ```
* Result will show:

  * Annotated image
  * Total Cars
  * Total People
* Click **Save Result** if needed

---

# 🔹 TASK 2 – SIGN LANGUAGE DETECTION

## 🎯 Objective

* Detect 10 sign letters:
  A, B, C, D, E, H, L, O, T, Y
* Word formation
* Real-time camera detection
* Time restriction:
  ⏰ Only works from 6 PM – 10 PM

---

## 🧠 System Logic

1. ResNet18 trained on sign dataset.
2. Upload image OR use webcam.
3. Model predicts letter.
4. Letters appended to form word.
5. If time not between 18–22:
   → Error message shown.

---

## ▶ How To Run

```
cd Task2/gui
python app.py
```

### Upload Mode:

* Click Upload Image
* Select from:

  ```
  Task2/dataset/test/
  ```

### Camera Mode:

* Click Start Camera
* Press Q to capture letter

---

# 🔹 TASK 3 – NATIONALITY DETECTION SYSTEM

## 🎯 Objective

Predict:

* 🌍 Nationality
* 😊 Emotion

Conditional Outputs:

| Nationality  | Extra Outputs              |
| ------------ | -------------------------- |
| Indian       | Age + Dress Color          |
| UnitedStates | Age Only                   |
| African      | Dress Color Only           |
| Other        | Only Nationality + Emotion |

---

## 🧠 What Happens Internally

Models Used:

* Nationality CNN
* Emotion CNN
* Age CNN
* Dress Color (OpenCV-based)

Logic Flow:

1. Predict nationality
2. Predict emotion
3. Apply conditional logic
4. Show additional outputs accordingly

---

## ▶ How To Run

```
cd Task3/gui
python app.py
```

Upload any image from:

```
Task3/dataset/raw/
```

Results displayed in structured format.

---

# 🔹 TASK 4 – LONG HAIR GENDER OVERRIDE

## 🎯 Objective

Override Gender Based on Hair Length
ONLY if age between 20–30.

Rules:

If age 20–30:

* Long hair → Female
* Short hair → Male

If age outside range:

* Normal gender prediction

---

## 🧠 System Flow

1. Predict Gender
2. Predict Age Group
3. Detect Hair Length
4. Apply override logic
5. Show final gender

---

## ▶ Run GUI

```
cd Task4/gui
python app.py
```

Upload any face image.

---

# 🔹 TASK 5 – VOICE AGE & EMOTION DETECTION

## 🎯 Objective

* Detect age from voice
* If Female voice → Reject
* If Male voice:

  * Age < 60 → Show Age
  * Age ≥ 60 → Show Age + Emotion

---

## 🧠 System Internals

1. Voice file → MFCC extraction
2. Gender model prediction
3. Age model prediction
4. Emotion model prediction (if senior)
5. Conditional logic applied

---

## ▶ How To Run

```
cd Task5/gui
python app.py
```

### Steps:

* Upload voice file (.wav)
* If female → message shown
* If male → age predicted
* If senior → emotion predicted

---

# 🔹 TASK 6 – SENIOR CITIZEN IDENTIFICATION

## 🎯 Objective

Real-time webcam system:

* Detect multiple persons
* Predict age & gender
* If age > 60:

  * Mark as Senior Citizen
  * Log to CSV with:

    * Age group
    * Gender
    * Time

---

## 🧠 Stability Logic Added

* 5 consecutive frames required
* 10 second cooldown
* Prevents false logging

---

## ▶ How To Run

```
cd Task6
python main.py
```

Press Q to exit.

Log file created in:

```
Task6/logs/visit_log.csv
```

---

# 📊 MODEL ACCURACY SUMMARY

| Task   | Approx Accuracy             |
| ------ | --------------------------- |
| Task 1 | ~96–97%                     |
| Task 2 | ~93%                        |
| Task 3 | ~80%                        |
| Task 4 | ~74%                        |
| Task 5 | Moderate (Small dataset)    |
| Task 6 | Same as Age & Gender models |

---

# 💻 REQUIREMENTS

Install dependencies:

```
pip install torch torchvision
pip install opencv-python
pip install pillow
pip install numpy
pip install pandas
pip install scikit-learn
pip install librosa
```

---

# 🏗 TECHNICAL CONCEPTS USED

* CNN Architecture Design
* Transfer Learning
* ImageFolder Dataset
* MFCC Feature Extraction
* Real-Time Webcam Capture
* Haar Cascade Face Detection
* Conditional AI Systems
* GUI Integration
* Model Path Handling
* CSV Logging System

---

# 🎓 LEARNING OUTCOMES

Through this project, the following skills were developed:

* End-to-End ML Pipeline
* Dataset Preparation
* Custom CNN Building
* Deployment with GUI
* Real-Time System Integration
* Debugging Path Errors
* Model Stability Enhancement
* Logical AI Decision Systems

---

# 📌 HOW TO SUBMIT

Submit:

* Complete project folder
* README file
* Model files (.pth)
* Screenshots of GUI
* Demo video (optional but recommended)

---

# 🏆 FINAL STATUS

All 6 tasks:
✔ Fully implemented
✔ Models trained
✔ GUI integrated
✔ Conditional logic working
✔ Real-time systems stable
✔ Logging functional

---

# 🚀 PROJECT LEVEL

This is not a beginner project.

It demonstrates:

* Practical ML system design
* Applied AI problem solving
* Deployment-level understanding

---

# 📞 END OF DOCUMENTATION

For any clarification:

* Review each task folder
* Check individual training files
* Refer GUI app.py for interface behavior

---

**Project Complete.**
