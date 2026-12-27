"""运营仪表盘仅汇总统计字段，最近会话列表单独分页。"""

from typing import Optional

from mediZJ.api.models.dashboard import DashboardStats
from mediZJ.api.services.knowledge_service import get_knowledge_base_size
from mediZJ.api.services.session_service import list_sessions
from mediZJ.memory.session_db import SessionDB


def get_dashboard_stats(user_id: Optional[str] = None) -> DashboardStats:
    db = SessionDB()
    with db.transaction():
        metrics = db.session_metrics(user_id)
        recent = list_sessions(limit=10, user_id=user_id)
        health_tasks = db.get_health_task_metrics(user_id)
    return DashboardStats(
        **metrics,
        recent_sessions=recent,
        knowledge_base_size=get_knowledge_base_size(),
        health_task_stats=health_tasks,
    )
