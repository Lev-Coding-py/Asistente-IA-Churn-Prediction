from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse
from pydantic import BaseModel

import pandas as pd
import joblib

from ai_engine.explain import explicar_cliente


# =========================================
# CARGAR MODELO
# =========================================

model = joblib.load(
    "modelos_serializados/churn_model_BEST.pkl"
)


# =========================================
# FASTAPI
# =========================================

app = FastAPI()


# =========================================
# CORS
# =========================================

app.add_middleware(

    CORSMiddleware,

    allow_origins=["*"],

    allow_methods=["*"],

    allow_headers=["*"],
)


# =========================================
# STATIC
# =========================================

app.mount(

    "/static",

    StaticFiles(directory="static"),

    name="static"
)


# =========================================
# HOME
# =========================================

@app.get("/")
def home():

    return FileResponse(
        "templates/churn_predictor_app.html"
    )


# =========================================
# SCHEMA
# =========================================

class Cliente(BaseModel):

    SeniorCitizen: int

    tenure: float

    TotalCharges: float

    Contract_Month_to_month: int = 0
    Contract_One_year: int = 0
    Contract_Two_year: int = 0

    PaymentMethod_Bank_transfer_automatic: int = 0
    PaymentMethod_Credit_card_automatic: int = 0
    PaymentMethod_Electronic_check: int = 0
    PaymentMethod_Mailed_check: int = 0

    OnlineSecurity_No: int = 0
    OnlineSecurity_No_internet_service: int = 0
    OnlineSecurity_Yes: int = 0

    TechSupport_No: int = 0
    TechSupport_No_internet_service: int = 0
    TechSupport_Yes: int = 0


# =========================================
# DATAFRAME
# =========================================

def preparar_datos(cliente):

    return pd.DataFrame([{

        "SeniorCitizen":
            cliente.SeniorCitizen,

        "tenure":
            cliente.tenure,

        "TotalCharges":
            cliente.TotalCharges,

        "Contract_Month-to-month":
            cliente.Contract_Month_to_month,

        "Contract_One year":
            cliente.Contract_One_year,

        "Contract_Two year":
            cliente.Contract_Two_year,

        "PaymentMethod_Bank transfer (automatic)":
            cliente.PaymentMethod_Bank_transfer_automatic,

        "PaymentMethod_Credit card (automatic)":
            cliente.PaymentMethod_Credit_card_automatic,

        "PaymentMethod_Electronic check":
            cliente.PaymentMethod_Electronic_check,

        "PaymentMethod_Mailed check":
            cliente.PaymentMethod_Mailed_check,

        "OnlineSecurity_No":
            cliente.OnlineSecurity_No,

        "OnlineSecurity_No internet service":
            cliente.OnlineSecurity_No_internet_service,

        "OnlineSecurity_Yes":
            cliente.OnlineSecurity_Yes,

        "TechSupport_No":
            cliente.TechSupport_No,

        "TechSupport_No internet service":
            cliente.TechSupport_No_internet_service,

        "TechSupport_Yes":
            cliente.TechSupport_Yes,
    }])


# =========================================
# HEALTH
# =========================================

@app.get("/health")
def health():

    return {
        "status": "ok"
    }


# =========================================
# PREDICCION
# =========================================

@app.post("/predecir")
def predecir(cliente: Cliente):

    try:

        # =========================
        # DATAFRAME
        # =========================

        df = preparar_datos(cliente)

        # =========================
        # PREDICCION
        # =========================

        pred = int(
            model.predict(df)[0]
        )

        # =========================
        # PROBABILIDADES
        # =========================

        prob_no, prob_churn = (
            model.predict_proba(df)[0]
        )

        # =========================
        # MAPEO SEMANTICO
        # =========================

        contrato = (

            "Mes a mes"

            if cliente.Contract_Month_to_month

            else "1 año"

            if cliente.Contract_One_year

            else "2 años"
        )

        seguridad = (

            "No"

            if cliente.OnlineSecurity_No

            else "Sí"

            if cliente.OnlineSecurity_Yes

            else "Sin internet"
        )

        soporte = (

            "No"

            if cliente.TechSupport_No

            else "Sí"

            if cliente.TechSupport_Yes

            else "Sin internet"
        )

        pago = (

            "Electronic Check"

            if cliente.PaymentMethod_Electronic_check

            else "Bank Transfer"

            if cliente.PaymentMethod_Bank_transfer_automatic

            else "Credit Card"

            if cliente.PaymentMethod_Credit_card_automatic

            else "Mailed Check"
        )

        # =========================
        # EXPLICACION IA
        # =========================

        explicacion = explicar_cliente(

            {

                "contrato":
                    contrato,

                "tenure":
                    cliente.tenure,

                "seguridad":
                    seguridad,

                "soporte":
                    soporte,

                "pago":
                    pago
            },

            pred,

            prob_churn
        )

        # =========================
        # RESPONSE
        # =========================

        return {

            "prediccion":
                pred,

            "resultado":

                "CHURN ⚠️"

                if pred == 1

                else "NO CHURN ✅",

            "probabilidad_churn":
                round(prob_churn, 4),

            "probabilidad_no_churn":
                round(prob_no, 4),

            "explicacion_ia":
                explicacion
        }

    except Exception as e:

        raise HTTPException(

            status_code=500,

            detail=str(e)
        )