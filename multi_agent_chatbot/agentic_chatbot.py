import os

import chainlit as cl
from agents import InputGuardrailTripwireTriggered, Runner, SQLiteSession
from dotenv import load_dotenv
from nutrition_agent import create_breakfast_advisor, create_exa_server
from openai import AsyncOpenAI
from openai.types.responses import ResponseTextDeltaEvent

load_dotenv()


@cl.on_chat_start
async def on_chat_start():
    cl.user_session.set("agent_session", SQLiteSession(cl.user_session.get("id")))


@cl.on_message
async def on_message(message: cl.Message):
    if not all(os.getenv(key) for key in ("GEMINI_API_KEY", "EXA_API_KEY")):
        await cl.Message(content="The service owner needs to configure the Gemini and Exa keys before chat is available.").send()
        return

    msg = cl.Message(content="")
    try:
        async with AsyncOpenAI(
            api_key=os.environ["GEMINI_API_KEY"],
            base_url="https://generativelanguage.googleapis.com/v1beta/openai/",
        ) as client, create_exa_server() as search:
            result = Runner.run_streamed(
                create_breakfast_advisor(search, client),
                message.content,
                session=cl.user_session.get("agent_session"),
            )
            async for event in result.stream_events():
                if event.type == "raw_response_event" and isinstance(event.data, ResponseTextDeltaEvent):
                    await msg.stream_token(event.data.delta)
    except InputGuardrailTripwireTriggered:
        msg.content = "Please ask about food, calories, or breakfast planning."
    except Exception:
        msg.content = "The nutrition service could not complete your request. Please try again."
    await msg.send()


@cl.password_auth_callback
def auth_callback(username: str, password: str):
    if username and password and (username, password) == (
        os.getenv("CHAINLIT_USERNAME"),
        os.getenv("CHAINLIT_PASSWORD"),
    ):
        return cl.User(identifier=username, metadata={"role": "student", "provider": "credentials"})
    return None
