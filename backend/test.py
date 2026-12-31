from pipecat.services.moonshine.stt import (
    MoonshineSTTService,
    Model,
)

stt = MoonshineSTTService(
    settings=MoonshineSTTService.Settings(
        model=Model.SMALL_STREAMING,
        language="en",
    )
)

print("Moonshine initialized successfully!") 