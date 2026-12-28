"""问答接口的请求/响应模型"""
from typing import Dict, Any, List, Literal, Optional
from pydantic import BaseModel, Field, model_validator

from mediZJ.core.llm_client import ReasoningEffort


DEFAULT_CHAT_EFFORT: ReasoningEffort = "low"


class Citation(BaseModel):
    """知识库引用"""
    index: int
    doc_id: str = ""
    source: str = ""
    disease: str = ""
    type: str = ""
    filename: str = ""
    score: float = 0.0
    snippet: str = ""
    content: str = ""


class ChatRequest(BaseModel):
    """问答请求"""
    question: str
    answer_style: Literal["auto", "concise", "detailed"] = "auto"
    reasoning_effort: Optional[Literal["auto"] | ReasoningEffort] = DEFAULT_CHAT_EFFORT
    session_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,128}$")
    context: Optional[Dict[str, Any]] = None
    # 用户标识：用于隔离个人健康档案，缺省为 default（单用户兼容行为）
    user_id: Optional[str] = Field(default=None, pattern=r"^[A-Za-z0-9_-]{1,64}$")
    # 图片 URL 列表（用于多模态分析，先上传后引用）
    images: Optional[List[str]] = Field(default=None, max_length=5)

    @model_validator(mode="after")
    def validate_question(self) -> "ChatRequest":
        if not self.question.strip() and not self.images:
            raise ValueError("请输入问题或上传图片")
        return self


class ChatResponse(BaseModel):
    """问答响应"""
    answer: str
    suggestions: List[str] = []
    session_id: str
    assistant_message_id: str = ""
    trace_id: str = ""
    swarm_enabled: bool = False
    agents_involved: List[str] = []
    subtasks_completed: int = 0
    total_time: float = 0.0
    swarm_metadata: Dict[str, Any] = {}
    timeout_occurred: bool = False
    usage: Dict[str, int] = {}  # {"prompt_tokens": N, "completion_tokens": N, "total_tokens": N}
    citations: List[Citation] = []


class MessageItem(BaseModel):
    """单条消息"""
    role: str
    content: str
    images: Optional[List[str]] = None
    timestamp: Optional[str] = None


class MessageHistory(BaseModel):
    """会话历史"""
    session_id: str
    messages: List[MessageItem] = []


class AnswerRequest(BaseModel):
    """问卷答案提交请求"""
    questionnaire_id: str
    answers: Dict[str, Any]
    session_id: str


class AnswerResponse(BaseModel):
    """问卷答案提交响应"""
    success: bool
    message: str = ""
