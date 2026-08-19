# Drowsiness Detection using OpenCV

A real-time, rule-based computer vision system for detecting driver drowsiness using facial landmarks, Eye Aspect Ratio (EAR), temporal eye-closure analysis, and an audio alarm.

The system can operate in two modes:

1. **Real-time detection** using a webcam
2. **Offline evaluation** using recorded videos with JSON-based ground-truth annotations

---

## Table of Contents

- [Overview](#overview)
- [Features](#features)
- [System Architecture](#system-architecture)
- [How It Works](#how-it-works)
- [Eye Aspect Ratio](#eye-aspect-ratio)
- [Drowsiness Detection Logic](#drowsiness-detection-logic)
- [Project Structure](#project-structure)
- [Requirements](#requirements)
- [Installation](#installation)
- [Running the Live Detector](#running-the-live-detector)
- [Running the Evaluation](#running-the-evaluation)
- [Ground Truth Annotations](#ground-truth-annotations)
- [Evaluation Metrics](#evaluation-metrics)
- [Evaluation Results](#evaluation-results)
- [File Description](#file-description)
- [Limitations](#limitations)
- [Future Improvements](#future-improvements)
- [Technologies Used](#technologies-used)
- [Author](#author)

---

# Overview

Drowsiness is an important safety concern in situations such as driving and operating machinery.

This project implements a lightweight rule-based drowsiness detection pipeline using **OpenCV** and **MediaPipe Face Mesh**.

Instead of using a trained machine-learning classifier, the system estimates the openness of the eyes using facial landmarks and calculates the **Eye Aspect Ratio (EAR)**.

When the EAR remains below a predefined threshold for a sufficient amount of time, the system classifies the current state as drowsy and activates an audio alarm.

The project also includes an evaluation pipeline that compares detector predictions against time-based ground-truth annotations stored in JSON files.

---

# Features

## Real-Time Detection

- Real-time webcam input
- Face landmark detection using MediaPipe Face Mesh
- Detection of both left and right eyes
- Eye Aspect Ratio (EAR) calculation
- Temporal eye-closure tracking
- Drowsiness classification
- Live EAR visualization
- Real-time drowsiness warning
- Audio alarm when drowsiness is detected

## Evaluation Pipeline

- Evaluation using recorded videos
- Frame-by-frame processing
- Video FPS-based timestamp calculation
- JSON-based ground-truth annotations
- Automatic comparison between prediction and ground truth
- Confusion matrix calculation
- Accuracy calculation
- Recall calculation
- Precision calculation
- F1-score calculation

Evaluation metrics : 
<img width="333" height="217" alt="image" src="https://github.com/user-attachments/assets/c0eeb114-9535-4a8c-a653-5588693618d5" />


## Visualization

The live detector displays:

- Webcam feed
- Current EAR value
- EAR threshold
- Eye-closure duration
- Current detection state
- Real-time EAR graph

---

# System Architecture

```text
                    ┌──────────────────┐
                    │   Webcam Input   │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ OpenCV Frame     │
                    │ Capture          │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ MediaPipe Face   │
                    │ Mesh             │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ Eye Landmarks    │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ EAR Calculation  │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ EAR Threshold    │
                    └────────┬─────────┘
                             │
                             ▼
                    ┌──────────────────┐
                    │ Temporal Eye     │
                    │ Closure Analysis │
                    └────────┬─────────┘
                             │
                             ▼
                  ┌──────────────────────┐
                  │ Drowsiness Decision  │
                  └──────────┬───────────┘
                             │
                    ┌────────┴────────┐
                    │                 │
                    ▼                 ▼
                ┌───────┐       ┌───────────┐
                │ Awake │       │  Drowsy   │
                └───────┘       └─────┬─────┘
                                      │
                                      ▼
                                ┌───────────┐
                                │   Alarm   │
                                └───────────┘
