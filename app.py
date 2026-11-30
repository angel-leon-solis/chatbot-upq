import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
import unicodedata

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

def elegir_fragmento(respuesta, detalles):
    frases = re.split(r"(?<=[.!?])\s+", respuesta.strip())
    coincidencias = []

    for frase in frases:
        palabras = set(re.findall(r"\w+", frase.lower()))
        puntaje = len(detalles & palabras)

        if puntaje:
            coincidencias.append((puntaje, frase))

    if not coincidencias:
        return None

    mejor = max(puntaje for puntaje, frase in coincidencias)
    return " ".join(
        frase for puntaje, frase in coincidencias if puntaje == mejor
    )

def normalizar_pregunta(pregunta):
    texto = re.sub(r"[^\w\s]", " ", pregunta.lower())
    texto = " ".join(texto.split())

    # Admitimos tanto "dónde está" como "donde esta".
    sin_acentos = "".join(
        letra for letra in unicodedata.normalize("NFD", texto)
        if not unicodedata.combining(letra)
    )

    patron_ubicacion = (
        r"(?:por )?donde (?:esta|queda) "
        r"(?:la (?:upq|uni|universidad)|el campus)(?: de la upq)?"
    )

    if re.fullmatch(patron_ubicacion, sin_acentos):
        return "cuál es la dirección del campus de la upq"

    return texto

def responder(pregunta):
    texto = normalizar_pregunta(pregunta)
    anterior = st.session_state.get("ultima_intencion")

    
    es_seguimiento = texto.startswith(("y si ", "y para eso ", "en ese caso "))

    if anterior and es_seguimiento:
        ficha_anterior = respuestas.loc[anterior]
        respuesta_anterior = ficha_anterior["respuesta_oficial"]

        # Buscamos un detalle concreto mencionado en la pregunta y en la respuesta.
        palabras_generales = {
            "estoy", "tengo", "tiene", "puedo", "puede", "quiero",
            "necesito", "hacer", "para", "caso", "esto", "tienen",
        }
        detalles = {
            palabra for palabra in texto.split()
            if len(palabra) >= 4 and palabra not in palabras_generales
        }
        palabras_respuesta = set(re.findall(r"\w+", respuesta_anterior.lower()))
        fragmento = elegir_fragmento(respuesta_anterior, detalles)

        if fragmento:
            return (
                f"{fragmento}\n\n"
                f"[Fuente oficial de la UPQ]({ficha_anterior['fuente']})"
            )

        if detalles & palabras_respuesta:
            tema = anterior.replace("_", " ")
            return (
                f"Sobre **{tema}**: {respuesta_anterior}\n\n"
                f"[Fuente oficial de la UPQ]({ficha_anterior['fuente']})"
            )

    # Las preguntas nuevas pasan por el mismo modelo y umbral que ya probaste.
    vector = vectorizador.transform([texto])
    if vector.nnz:
        probabilidades = modelo.predict_proba(vector)[0]
        posicion = probabilidades.argmax()

        if probabilidades[posicion] >= UMBRAL:
            intencion = modelo.classes_[posicion]
            st.session_state.ultima_intencion = intencion

            if intencion == "servicios_biblioteca":
                patron_lugar = (
                    r"\ben (?:qué|que) (?:edificio|piso|planta)\b|"
                    r"\b(?:dónde|donde) (?:está|esta|queda|se encuentra) "
                    r"(?:ubicada )?la biblioteca\b"
                )
                if re.search(patron_lugar, texto):
                    fuente = (
                        "https://www.upq.mx/igualdad_laboral/assets/"
                        "plan-de-accesibilidad-upq_2021.pdf"
                    )
                    return (
                        "La biblioteca está en la **planta baja del edificio D**.\n\n"
                        f"[Plan de Accesibilidad de la UPQ]({fuente})"
                    )

            ficha = respuestas.loc[intencion]
            if intencion == "mapa_campus":
                return ficha["respuesta_oficial"], "mapa_campus"
            return (
                f"{ficha['respuesta_oficial']}\n\n"
                f"[Fuente oficial de la UPQ]({ficha['fuente']})"
            )

    if anterior and es_seguimiento:
        tema = anterior.replace("_", " ")
        return (
            f"¿Sigues preguntando por **{tema}**? "
            "Dime qué requisito o parte del trámite quieres consultar."
        )

    st.session_state.ultima_intencion = None
    return (
        "¿Puedes darme un poco más de detalle? Puedo ayudarte con temas "
        "como constancias, servicio social o acceso al SII."
    )    


def mostrar_mensaje(rol, contenido, intencion=None):
    with st.chat_message(rol):
        if rol == "user":
            st.write(contenido)
            return

        st.markdown(contenido)

        if intencion == "mapa_campus":
            croquis = BASE / "datos" / "imagenes" / "croquis_upq.jpeg"
            if croquis.is_file():
                st.image(str(croquis), caption="Croquis del campus de la UPQ")
            else:
                st.info("El croquis del campus aún no está disponible.")


if "mensajes" not in st.session_state:
    st.session_state.mensajes = []

for mensaje in st.session_state.mensajes:
    mostrar_mensaje(*mensaje)

pregunta = st.chat_input("Escribe tu pregunta sobre la UPQ")

if pregunta:
    mostrar_mensaje("user", pregunta)
    st.session_state.mensajes.append(("user", pregunta))

    respuesta = responder(pregunta)
    if isinstance(respuesta, tuple):
        contenido, intencion = respuesta
    else:
        contenido, intencion = respuesta, None

    mostrar_mensaje("assistant", contenido, intencion)
    st.session_state.mensajes.append(("assistant", contenido, intencion))