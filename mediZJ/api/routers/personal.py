"""个人信息路由（三层架构：个人中心 + 待确认 + 病史记录）"""
from datetime import date
from typing import Dict, List
from fastapi import APIRouter, Depends, HTTPException
from pydantic import BaseModel

from mediZJ.memory.personal_profile import PersonalProfile
from mediZJ.api.auth import get_current_user

router = APIRouter(prefix="/api/personal", tags=["personal"])

def _get_profile(user: dict) -> PersonalProfile:
    """获取当前登录用户的档案管理器。"""

    return PersonalProfile(user_id=user["user_id"])


# ========== Pydantic 模型 ==========

class PersonalInfoItem(BaseModel):
    key: str
    value: str


class PendingItemSchema(BaseModel):
    key: str
    value: str
    source_date: str
    confidence: str
    is_record: bool = False
    record_date: str = ""
    symptoms: str = ""
    duration: str = ""
    medication: str = ""
    outcome: str = ""


class MedicalRecordSchema(BaseModel):
    date: str
    description: str
    symptoms: str = ""
    duration: str = ""
    medication: str = ""
    outcome: str = ""


class PersonalInfoResponse(BaseModel):
    info: Dict[str, str]
    items: List[PersonalInfoItem]
    pending_items: List[PendingItemSchema] = []
    medical_records: List[MedicalRecordSchema] = []


class PersonalInfoUpdate(BaseModel):
    items: List[PersonalInfoItem]


class PendingConfirmRequest(BaseModel):
    key: str
    value: str
    record_date: str = ""


class MedicalRecordsUpdate(BaseModel):
    records: List[MedicalRecordSchema]


# ========== 个人中心（已确认信息） ==========

@router.get("", response_model=PersonalInfoResponse)
async def get_personal_info(
    user: dict = Depends(get_current_user),
):
    """获取个人信息（已确认 + 待确认 + 病史记录）"""
    profile_manager = _get_profile(user)
    # 已确认信息
    info = profile_manager.load()
    items = [PersonalInfoItem(key=k, value=v) for k, v in info.items()]

    # 待确认信息
    pending = profile_manager.load_pending()
    pending_items = [
        PendingItemSchema(
            key=p.key, value=p.value,
            source_date=p.source_date, confidence=p.confidence,
            is_record=p.is_record,
            record_date=p.record_date,
            symptoms=p.symptoms,
            duration=p.duration,
            medication=p.medication,
            outcome=p.outcome,
        )
        for p in pending
    ]

    # 病史记录
    records = profile_manager.load_records()
    medical_records = [
        MedicalRecordSchema(
            date=r.date, description=r.description,
            symptoms=r.symptoms, duration=r.duration,
            medication=r.medication, outcome=r.outcome,
        )
        for r in records
    ]

    return PersonalInfoResponse(
        info=info, items=items,
        pending_items=pending_items,
        medical_records=medical_records,
    )


@router.put("", response_model=PersonalInfoResponse)
async def update_personal_info(
    body: PersonalInfoUpdate,
    user: dict = Depends(get_current_user),
):
    """更新个人信息（全量替换已确认信息）"""
    profile_manager = _get_profile(user)
    info_dict = {}
    for item in body.items:
        key = item.key.strip()
        value = item.value.strip()
        if not key or not value or "：" in key or len(key.splitlines()) > 1 or len(value.splitlines()) > 1:
            raise HTTPException(status_code=400, detail="请填写完整的单行档案，字段名不能含全角冒号")
        if key in info_dict:
            raise HTTPException(status_code=400, detail="档案字段名不能重复")
        info_dict[key] = value
    profile_manager.save(info_dict)

    items = [PersonalInfoItem(key=k, value=v) for k, v in info_dict.items()]

    # 重新加载待确认和病史
    pending = profile_manager.load_pending()
    pending_items = [
        PendingItemSchema(
            key=p.key, value=p.value,
            source_date=p.source_date, confidence=p.confidence,
            is_record=p.is_record,
            record_date=p.record_date,
            symptoms=p.symptoms,
            duration=p.duration,
            medication=p.medication,
            outcome=p.outcome,
        )
        for p in pending
    ]
    records = profile_manager.load_records()
    medical_records = [
        MedicalRecordSchema(
            date=r.date, description=r.description,
            symptoms=r.symptoms, duration=r.duration,
            medication=r.medication, outcome=r.outcome,
        )
        for r in records
    ]

    return PersonalInfoResponse(
        info=info_dict, items=items,
        pending_items=pending_items,
        medical_records=medical_records,
    )


# ========== 待确认暂存区 ==========

@router.post("/pending/confirm")
async def confirm_pending_item(
    body: PendingConfirmRequest,
    user: dict = Depends(get_current_user),
):
    """确认待确认条目：从暂存区移入已确认信息"""
    # confirm_pending 内部会同时：从 PENDING.md 删除 + 写入 CONFIRMED.md
    success = _get_profile(user).confirm_pending(body.key, body.value, body.record_date)
    if not success:
        raise HTTPException(status_code=409, detail="待确认条目已变化，请刷新档案")
    return {"status": "ok", "key": body.key, "value": body.value}


@router.post("/pending/dismiss")
async def dismiss_pending_item(
    body: PendingConfirmRequest,
    user: dict = Depends(get_current_user),
):
    """丢弃待确认条目"""
    if not _get_profile(user).dismiss_pending(body.key, body.value, body.record_date):
        raise HTTPException(status_code=409, detail="待确认条目已变化，请刷新档案")
    return {"status": "ok", "key": body.key, "value": body.value}


# ========== 病史记录 ==========

@router.get("/records")
async def get_medical_records(
    user: dict = Depends(get_current_user),
):
    """获取病史记录列表"""
    records = _get_profile(user).load_records()
    return {
        "records": [
            {
                "date": r.date,
                "description": r.description,
                "symptoms": r.symptoms,
                "duration": r.duration,
                "medication": r.medication,
                "outcome": r.outcome,
            }
            for r in records
        ]
    }


@router.put("/records")
async def update_medical_records(
    body: MedicalRecordsUpdate,
    user: dict = Depends(get_current_user),
):
    """更新病史记录（全量替换）"""
    from mediZJ.memory.personal_profile import MedicalRecord
    for item in body.records:
        item.date = item.date.strip()
        item.description = item.description.strip()
        try:
            parsed = date.fromisoformat(item.date + "-01" if len(item.date) == 7 else item.date)
            if item.date not in (parsed.isoformat(), parsed.isoformat()[:7]):
                raise ValueError
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="日期请填写有效的 YYYY-MM 或 YYYY-MM-DD") from exc
        if not item.description:
            raise HTTPException(status_code=400, detail="请填写病史描述")
    records = [
        MedicalRecord(
            date=r.date, description=r.description,
            symptoms=r.symptoms, duration=r.duration,
            medication=r.medication, outcome=r.outcome,
        )
        for r in body.records
    ]
    _get_profile(user).save_records(records)
    return {"status": "ok", "count": len(records)}
