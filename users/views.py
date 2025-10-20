from django.contrib import messages
from django.shortcuts import render, HttpResponse
from django.conf import settings
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import MinMaxScaler
from .forms import UserRegistrationForm
from .models import UserRegistrationModel
from keras.models import Sequential
from keras.layers import Dense,Input
from sklearn.model_selection import train_test_split
from xgboost import XGBClassifier

# Load the dataset and preprocessor globally
path = os.path.join(settings.MEDIA_ROOT, 'parkinsons.csv')
df = pd.read_csv(path)
features = df[['NHR', 'HNR', 'RPDE', 'DFA', 'PPE']]
labels = df['status']
y_reg = df['total_UPDRS']
scaler = MinMaxScaler((-1, 1))
x = scaler.fit_transform(features)
y = labels
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.2, random_state=5)
x_train_r, x_test_r, y_train_reg, y_test_reg = train_test_split(x, y_reg, test_size=0.2, random_state=5)
xgb=XGBClassifier(n_estimators=400,       
    learning_rate=0.02,     
    max_depth=5,            
    min_child_weight=2,     
    subsample=0.8,          
    colsample_bytree=0.8,   
    gamma=0.2,              
    reg_alpha=0.1,          
    reg_lambda=1.0,         
    random_state=42,
    use_label_encoder=False,
    eval_metric='logloss')
xgb.fit(x_train, y_train)
# Define and train the ANN model
ann_model = Sequential([
    Input(shape=(x_train_r.shape[1],)),
    Dense(16, activation='relu'),
    Dense(8, activation='relu'),
    Dense(1)  
])
ann_model.compile(optimizer='adam', loss='mean_squared_error', metrics=['mae'])
ann_model.fit(x_train_r, y_train_reg, epochs=10, batch_size=8, verbose=0)

# Create your views here.
def UserRegisterActions(request):
    if request.method == 'POST':
        form = UserRegistrationForm(request.POST)
        if form.is_valid():
            print('Data is Valid')
            form.save()
            messages.success(request, 'You have been successfully registered')
            form = UserRegistrationForm()
            return render(request, 'UserRegistrations.html', {'form': form})
        else:
            messages.success(request, 'Email or Mobile Already Existed')
            print("Invalid form")
    else:
        form = UserRegistrationForm()
    return render(request, 'UserRegistrations.html', {'form': form})


def UserLoginCheck(request):
    if request.method == "POST":
        loginid = request.POST.get('loginname')
        pswd = request.POST.get('pswd')
        print("Login ID = ", loginid, ' Password = ', pswd)
        try:
            check = UserRegistrationModel.objects.get(loginid=loginid, password=pswd)
            status = check.status
            print('Status is = ', status)
            if status == "activated":
                request.session['id'] = check.id
                request.session['loggeduser'] = check.name
                request.session['loginid'] = loginid
                request.session['email'] = check.email
                print("User id At", check.id, status)
                return render(request, 'users/UserHome.html', {})
            else:
                messages.success(request, 'Your Account Not at activated')
                return render(request, 'UserLogin.html')
        except Exception as e:
            print('Exception is ', str(e))
            pass
        messages.success(request, 'Invalid Login id and password')
    return render(request, 'UserLogin.html', {})


def UserHome(request):
    return render(request, 'users/UserHome.html', {})


def user_view_dataset(request):
    path = os.path.join(settings.MEDIA_ROOT, 'parkinsons.csv')
    df = pd.read_csv(path)
    df = df.drop(['sex','test_time','Jitter(%)','Jitter(Abs)','Jitter:RAP','Jitter:PPQ5','Jitter:DDP','Shimmer','Shimmer(dB)','Shimmer:APQ3'
                  ,'Shimmer:APQ5','Shimmer:APQ11','Shimmer:DDA'], axis=1)
    df_html = df.to_html()
    return render(request, 'users/view_data.html', {'df': df_html})


def user_model_evaluations(request):
    from .utility.parkinson_utility import start_models
    result = start_models()
    print(result)
    return render(request, 'users/model_results.html', result)


def user_predict_form(request):
    if request.method == 'POST':
        try:
            nhr = float(request.POST.get('NHR'))
            hnr = float(request.POST.get('HNR'))
            rpde = float(request.POST.get('RPDE'))
            dfa = float(request.POST.get('DFA'))
            ppe = float(request.POST.get('PPE'))

            test_data = np.array([[nhr, hnr, rpde, dfa, ppe]])
            scaled_input = scaler.transform(test_data)
            disease_pred = xgb.predict(scaled_input)[0]
            diagnosis = "Parkinson's Detected" if disease_pred == 1 else "Healthy"
            updrs_pred = float(ann_model.predict(scaled_input)[0][0])
            if updrs_pred < 20 and disease_pred==1:
                severity = "Mild"
            elif updrs_pred < 30 and disease_pred==1:
                severity="Moderate"
            elif updrs_pred > 30 and disease_pred==1:
                severity = "Severe"
            else:
                severity = "None"
            print(updrs_pred,disease_pred)
            return render(request, "users/parkinson_form.html",
                          {"test_data": [nhr, hnr, rpde, dfa, ppe], "diagnosis": diagnosis,"severity": severity})
        except ValueError:
            return render(request, 'users/parkinson_form.html', {'error': 'Invalid input. Please enter numbers for all fields.'})
    else:
        return render(request, 'users/parkinson_form.html', {})
