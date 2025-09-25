import joblib
import pandas as pd
from flask import Flask, request, render_template

app = Flask(__name__)

# Load the trained model
model = joblib.load('gradient_boosting_eurovision.pkl')

# List of selected features
selected_features = ['acousticness', 'danceability', 'tempo', 'speechiness', 'valence']

@app.route('/', methods=['GET', 'POST'])
def predict_points():
    if request.method == 'POST':
        # Get user input for each feature
        input_data = []
        for feature in selected_features:
            value = request.form.get(feature, type=float)
            input_data.append(value)
        
        # Prepare input for prediction
        input_df = pd.DataFrame([input_data], columns=selected_features)
        prediction = model.predict(input_df)[0]
        return render_template('result.html', prediction=round(prediction, 2))
    
    return render_template('form.html', features=selected_features)

if __name__ == '__main__':
    app.run(debug=True)