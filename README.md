# Smart Water Distribution — Reinforcement Learning

### 🔗 Live App  
https://smart-water-rl-zxblhp35hh7gdhbpphbbcz.streamlit.app/

This project demonstrates a reinforcement-learning-based water distribution system using classical RL algorithms (Dynamic Programming, MC, TD, Q-learning).  
The Streamlit app provides simulations, policy visualizations, and exploration comparisons.

---

## 📁 Project Structure

smart-water-rl/
│── app.py
│── water_env.py
│── algorithm_utils.py
│── requirements.txt
│── README.md


---

## ▶️ Run Locally
```bash
git clone https://github.com/Jestin1507/smart-water-rl.git
cd smart-water-rl
python -m venv .venv
.venv\Scripts\activate      # Windows
pip install -r requirements.txt
streamlit run app.py


