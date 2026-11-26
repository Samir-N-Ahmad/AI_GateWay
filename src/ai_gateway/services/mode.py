from enum import Enum

class ChatMode(Enum):
    CLASSIFICATION = 0
    CHAT = 1
    SERVICE_ASSISTANT = 2


class InferenceMode(Enum):
    LOCAL = 0
    REMOTE = 1