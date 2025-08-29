# AI Future Directions — *Pioneering Tomorrow’s AI Innovations*

Repo for the assignment covering **Edge AI**, **AI–IoT**, **Human–AI collaboration**, **Quantum AI**, **Personalized Medicine**, and **Ethics**.

## Structure
```
ai-future-directions/
├── src/
│   ├── edge_ai/
│   │   ├── train_tflite_recyclables.py
│   │   └── edge_infer_tflite.py
│   ├── iot/
│   │   └── generate_iot_diagram.py
│   └── quantum/
│       └── quantum_bonus_demo.py
├── notebooks/
│   ├── edge_ai_tflite_demo.ipynb
│   └── quantum_bonus_qiskit.ipynb
├── report/
│   ├── report_template.md
│   ├── ethics_personalized_medicine.md
│   ├── iot_smart_agri_proposal.md
│   ├── concept_2030.md
│   └── references.md
├── presentation/
│   ├── pitch_deck.md
│   └── README.md
├── diagrams/
├── outputs/
├── data/
├── requirements.txt
└── README.md
```

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
```

### Edge AI prototype
- Colab notebook: `notebooks/edge_ai_tflite_demo.ipynb`
- Or local:
```bash
python src/edge_ai/train_tflite_recyclables.py --data_dir data/recyclables --epochs 5 --img_size 160 --quantize
python src/edge_ai/edge_infer_tflite.py --model outputs/recyclables.tflite --image path/to/test.jpg
```

### IoT Diagram
```bash
python src/iot/generate_iot_diagram.py
```

### Quantum Bonus
Run `notebooks/quantum_bonus_qiskit.ipynb` or `python src/quantum/quantum_bonus_demo.py`.

---
**Date:** 2025-08-29
