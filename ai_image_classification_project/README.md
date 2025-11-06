# AI-Powered Image Classification - Project

This archive contains the full project setup for the AI Developer assignment.

Files:
- train.py : full training script (train on full CIFAR-10)
- evaluate.py : evaluate saved model
- app_streamlit.py : simple Streamlit demo for inference
- README.md : this file
- Project_Report.pdf : placeholder short report
- REPORT.txt : text report summary
- model_NOT_INCLUDED.txt : explains model absence

Important:
- The environment used to prepare this archive did not have TensorFlow installed, so model.h5 is not included.
- To produce model.h5, install dependencies and run `python train.py` on your machine.
- For faster demo, reduce epochs or use a GPU.

How to run:
1. Create virtualenv:
   python -m venv venv
   source venv/bin/activate   # Linux/Mac
   venv\Scripts\activate    # Windows

2. Install requirements:
   pip install -r requirements.txt

3. Train (to create model.h5):
   python train.py

4. Evaluate:
   python evaluate.py

5. Run demo:
   streamlit run app_streamlit.py
