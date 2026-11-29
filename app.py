import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st

BASE = Path(__file__).resolve().parent
UMBRAL = 0.20

st.set_page_config(page_title="Chatbot UPQ")
st.title("Chatbot UPQ")
st.caption("Consulta información sobre trámites y servicios de la universidad.")


@st.cache_resource
def cargar_recursos():
    modelo = joblib.load(BASE / "modelos" / "modelo.pkl")
    vectorizador = joblib.load(BASE / "modelos" / "vectorizador.pkl")
    datos = pd.read_csv(BASE / "datos" / "preguntas_upq.csv")
    respuestas = datos.drop_duplicates("intencion").set_index("intencion")
    return modelo, vectorizador, respuestas


modelo, vectorizador, respuestas = cargar_recursos()


def responder(pregunta):
    texto = re.sub(r"[^\w\s]", " ", pregunta.lower())
    texto = " ".join(texto.split())
    vector = vectorizador.transform([texto])

    aclaracion = (
        "¿Puedes darme un poco más de detalle? Puedo ayudarte con temas "
        "como constancias, servicio social o acceso al SII."
    )
    if vector.nnz == 0:
        return aclaracion

    probabilidades = modelo.predict_proba(vector)[0]
    posicion = probabilidades.argmax()
    if probabilidades[posicion] < UMBRAL:
        return aclaracion

    intencion = modelo.classes_[posicion]
    ficha = respuestas.loc[intencion]
    return f"{ficha['respuesta_oficial']}\n\n[Fuente oficial de la UPQ]({ficha['fuente']})"


if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

for rol, contenido in st.session_state.mensajes:
    with st.chat_message(rol):
        st.markdown(contenido)

pregunta = st.chat_input("Escribe tu pregunta sobre la UPQ")

if pregunta:
    with st.chat_message("user"):
        st.write(pregunta)
    st.session_state.mensajes.append(("user", pregunta))

    respuesta = responder(pregunta)
    with st.chat_message("assistant"):
        st.markdown(respuesta)
    st.session_state.mensajes.append(("assistant", respuesta))