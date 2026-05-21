
============================================================
  THALES GROUP — PREDICTIVE MAINTENANCE DASHBOARD
  Complete Setup & Run Instructions
============================================================

YOUR PROJECT FILES:
  ✅ app.py                          ← Dashboard (Streamlit)
  ✅ pipeline.py                     ← AI Engine (Isolation Forest)
  ✅ Thales_Group_Manufacturing.csv  ← Your Dataset
  ✅ RUN_DASHBOARD.bat               ← One-click launcher (Windows)
  ✅ README.txt                      ← This file

============================================================
OPTION 1 — EASIEST: Double-click to run (Windows)
============================================================
  1. Double-click  RUN_DASHBOARD.bat
  2. Wait 30-60 seconds for AI model to train
  3. Browser opens at http://localhost:8501
  4. Your dashboard is LIVE! 🎉

============================================================
OPTION 2 — Run from CMD manually
============================================================
  Step 1: Open CMD in this folder
          (Hold Shift + Right-click → Open CMD here)

  Step 2: Install libraries (first time only):
          pip install streamlit scikit-learn plotly pandas numpy

  Step 3: Launch dashboard:
          streamlit run app.py

  Step 4: Open browser at:
          http://localhost:8501

============================================================
OPTION 3 — Run from Jupyter Notebook
============================================================
  Open Jupyter Notebook, create new cell, paste this:

  import subprocess, threading, time, webbrowser
  def run():
      subprocess.run(["streamlit","run","app.py"])
  threading.Thread(target=run, daemon=True).start()
  time.sleep(6)
  webbrowser.open("http://localhost:8501")

============================================================
DASHBOARD FEATURES:
============================================================

  📊 Tab 1 — OVERVIEW
     • 6 KPI cards (machines, records, risk counts)
     • Risk distribution donut chart
     • Top 10 highest risk machines bar chart
     • Sensor deviation heatmap (all 50 machines)
     • Anomaly score by operation mode & efficiency

  🔬 Tab 2 — MACHINE ANALYSIS
     • Select any of 50 machines
     • Hourly anomaly score timeline
     • 7-sensor deviation radar chart
     • Daily sensor trend (any sensor)
     • Anomaly score distribution histogram

  🚨 Tab 3 — MAINTENANCE ALERTS
     • High/Medium risk record counts
     • Priority maintenance schedule table
     • Inspection priority scatter matrix
     • Top 10 machines with recommended actions

  📈 Tab 4 — HISTORICAL TRENDS
     • Daily trend for top 5 riskiest machines
     • Risk counts stacked area chart over time
     • Risk escalation velocity bar chart
     • Error rate vs anomaly score correlation
     • Complete KPI table for all machines

  🎛️ SIDEBAR FILTERS:
     • Select specific machines (1-50)
     • Adjust risk threshold slider
     • Filter by operation mode
     • Pick custom date range

============================================================
AI MODEL DETAILS:
============================================================
  Algorithm    : Isolation Forest
  Trees        : 200
  Contamination: 5% (expected anomaly rate)
  Features     : 11 engineered features
  Records      : 100,000

  Risk Levels:
  🟢 Low Risk    → Anomaly Score 0.00 – 0.40
  🟠 Medium Risk → Anomaly Score 0.40 – 0.70
  🔴 High Risk   → Anomaly Score 0.70 – 1.00

============================================================
YOUR RESULTS:
============================================================
  Total Records  : 100,000
  High Risk      : 1,109  (1.1%)
  Medium Risk    : 29,747 (29.7%)
  Low Risk       : 69,144 (69.1%)
  Top Machine    : M-47 (Score: 0.3477)

============================================================
