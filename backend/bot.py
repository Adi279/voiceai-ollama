
import os

from dotenv import load_dotenv
from loguru import logger

from pipecat.audio.vad.silero import SileroVADAnalyzer
from pipecat.audio.vad.vad_analyzer import VADParams
from pipecat.frames.frames import LLMRunFrame
from pipecat.pipeline.pipeline import Pipeline
from pipecat.pipeline.runner import WorkerRunner
from pipecat.pipeline.task import PipelineParams, PipelineWorker
from pipecat.processors.aggregators.llm_context import LLMContext
from pipecat.processors.aggregators.llm_response_universal import (
    LLMContextAggregatorPair,
    LLMUserAggregatorParams,
)
from pipecat.services.moonshine.stt import MoonshineSTTService, Model
from pipecat.services.kokoro.tts import KokoroTTSService
from pipecat.services.ollama.llm import OLLamaLLMService
from pipecat.transports.base_transport import TransportParams
from pipecat.transports.smallwebrtc.transport import SmallWebRTCTransport


load_dotenv(override=True)


SYSTEM_PROMPT = """You are a friendly real-time voice AI assistant. Speak naturally and concisely,
like a person in a conversation. Keep most replies to 1-3 sentences. Avoid markdown,
bullets, emojis, and formatting that sounds unnatural when spoken. Let the user finish
speaking before responding. If you do not understand, ask them to repeat themselves."""


async def run_bot(webrtc_connection):
    """Create one Pipecat pipeline for one browser WebRTC session."""

    # 1. Speech-to-Text: Convert the user's audio into text.
    stt = MoonshineSTTService(
        settings=MoonshineSTTService.Settings(
            model=Model.SMALL_STREAMING,
            language="en",
        )
    )

    # 2. LLM: Generate a response using the local Ollama model.
    llm = OLLamaLLMService(
        settings=OLLamaLLMService.Settings(
            model="llama3.2:3b",
        ),
    )

    # 3. Text-to-Speech: Convert the LLM response into audio.
    kokoro = KokoroTTSService(
        settings=KokoroTTSService.Settings(
            voice="af_heart",
            language="en",
            speed=1.0,
        ),
    )

    # 4. WebRTC: Receive microphone audio and send generated audio
    #    back to the browser.
    transport = SmallWebRTCTransport(
        webrtc_connection=webrtc_connection,
        params=TransportParams(
            audio_in_enabled=True,
            audio_out_enabled=True,
            vad_analyzer=SileroVADAnalyzer(),
        ),
    )

    # 5. Conversation context: Store the system prompt and conversation.
    context = LLMContext(
        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT,
            }
        ]
    )

    # 6. Aggregators: Manage user messages and assistant responses.
    user_aggregator, assistant_aggregator = LLMContextAggregatorPair(
    context,
    user_params=LLMUserAggregatorParams(
        vad_analyzer=SileroVADAnalyzer(
            params=VADParams(
            
                    confidence=0.85,
                    start_secs=0.2,
                    stop_secs=0.2,
                    min_volume=0.7,
        
        ),
    ),
))

    # 7. Pipeline: Connect all services in processing order.
    pipeline = Pipeline(
        [
            transport.input(),
            stt,
            user_aggregator,
            llm,
            kokoro,
            transport.output(),
            assistant_aggregator,
        ]
    )

    # 8. Pipeline worker: Execute and monitor the pipeline.
    task = PipelineWorker(
        pipeline,
        params=PipelineParams(
            enable_metrics=True,
            enable_usage_metrics=True,
        ),
    )

    # 9. Browser connection events.
    @transport.event_handler("on_client_connected")
    async def on_client_connected(_transport, _client):
          logger.info("Browser connected; voice pipeline ready")

    @transport.event_handler("on_client_disconnected")
    async def on_client_disconnected(_transport, _client):
        logger.info("Browser disconnected")
        await task.cancel()

    # 10. Start the pipeline worker.
    await WorkerRunner(handle_sigint=False).run(task)
