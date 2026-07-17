import pickle as pkl 
from flask import Flask, render_template, request, url_for, redirect
import numpy as np

app = Flask(__name__)

@app.route('/')
def index():
    return render_template('index.html')


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    Team1 = str(request.args.get('Team1'))
    Team2 = str(request.args.get('Team2'))

    if Team1==Team2:
        return redirect(url_for('index'))

    TossWinner = int(request.args.get('TossWinner'))
    TossDecision = request.args.get('TossDecision')

    if TossDecision is not None:
        TossDecision = int(TossDecision)
    else:
        TossDecision = 0



    print(Team1, Team2,TossDecision, TossWinner)

    with open('vocab.pkl', 'rb') as f:
        vocab = pkl.load(f)
    with open('inv_vocab.pkl', 'rb') as f:
        inv_vocab = pkl.load(f)

    with open('model.pkl', 'rb') as f:
        model = pkl.load(f)

    cteam1 = inv_vocab[Team1]
    cteam2 = inv_vocab[Team2]


    arr=np.array([cteam1,cteam2,TossDecision,TossWinner]) .reshape(1,-1)
  
    prediction= model.predict(arr)

    if prediction == 0:
        return render_template('predict.html', data= Team1)
    else:
        return render_template('predict.html', data= Team2)


   
 



if __name__ == "__main__":
    app.run(debug=True)