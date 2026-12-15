from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .clock import RATES
from .store import LIMIT

ID = Annotated[str, Field(pattern=r"^[a-f0-9]{32}$")]
Hash = Annotated[str, Field(pattern=r"^[a-f0-9]{64}$")]
Text = Annotated[str, Field(min_length=1, max_length=2000)]
Money = Annotated[int, Field(ge=0, le=10**12)]
Unit = Annotated[float, Field(ge=0, le=1)]
Primitive = Literal["deterministic", "localized_edit", "global_restyle"]
Rate = Literal[*RATES]
Targets = Annotated[list[ID], Field(min_length=1, max_length=256)]


class Command(BaseModel):
    model_config = ConfigDict(
        extra="forbid", strict=True, allow_inf_nan=False, str_strip_whitespace=True
    )


class Project(Command):
    name: Text
    rate: Rate
    size: list[int] = [1920, 1080]

    @model_validator(mode="after")
    def dimensions(self):
        if (
            len(self.size) != 2
            or not all(64 <= v <= 3840 and v % 2 == 0 for v in self.size)
            or max(self.size) > 3 * min(self.size)
        ):
            raise ValueError("Choose two even dimensions, aspect between 1:3 and 3:1")
        if self.size[0] * self.size[1] > 4096 * 2304:
            raise ValueError("Canvas exceeds the supported pixel count")
        return self


class Settings(Command):
    name: Text | None = None
    cap: Money | None = None
    external_processing_enabled: bool = False


class Upload(Command):
    name: Annotated[str, Field(min_length=1, max_length=255)]
    bytes: Annotated[int, Field(gt=0, le=LIMIT)]


class Interpretation(Command):
    color: Literal["tags", "bt709-limited", "bt709-full", "srgb"] = "tags"
    png_rate: Rate | None = None
    flatten: Literal["black", "white"] | None = None
    audio_stream: Annotated[int, Field(ge=0)] | None = None


class Complete(Interpretation):
    sha: Hash
    kind: Literal["video", "sequence", "reference", "lut"]
    others: list[ID] = Field(default_factory=list, max_length=10799)


class Edit(Command):
    action: Literal["trim", "split", "move", "original", "insert", "remove", "confirm"]
    target: ID
    start: int = 0
    end: int | None = None
    index: int = 0
    cuts: list[int] = Field(default_factory=list, max_length=255)


class Lock(Command):
    locked: bool


class Reference(Command):
    id: ID
    role: Literal["palette", "lighting", "texture", "overall"]


class Look(Command):
    references: list[Reference] = Field(min_length=1, max_length=3)
    intent: Text
    preserve: Text


class Point(Command):
    x: Unit
    y: Unit


class Anchor(Command):
    frame: int
    points: list[Point] = Field(min_length=3, max_length=512)


class Grade(Command):
    exposure: float = Field(0, ge=-5, le=5)
    contrast: float = Field(1, ge=0, le=3)
    pivot: Unit = 0.5
    warmth: float = Field(0, ge=-1, le=1)
    lut: ID | None = None
    strength: Unit = 1


class Note(Command):
    text: Text
    start: int
    end: int
    anchor: int
    primitive: Primitive
    anchors: list[Anchor] = Field(default_factory=list, max_length=8)
    reference: ID | None = None
    grade: Grade = Grade()
    feather: int = Field(0, ge=0, le=64)
    dilation: int = Field(0, ge=0, le=64)
    parent: ID | None = None


class Plan(Command):
    shots: Targets


class Binding(Command):
    version: ID
    artifact: Hash
    plan_sha: Hash


class Finals(Command):
    previews: list[Binding] = Field(min_length=1, max_length=256)


class Approval(Command):
    plan_sha: Hash
    quote_sha: Hash
    spend_limit: Money


class Decision(Binding):
    stage: Literal["preview", "final"]
    accept: bool
    reason: str = Field("", max_length=1000)


class Reviews(Command):
    decisions: list[Decision] = Field(min_length=1, max_length=256)


class TrackingPlanRequest(Command):
    mask: ID
    support_sha: Hash


class MaskReview(Command):
    support_sha: Hash
    accept: bool


class BatchNotes(Command):
    shots: Targets
    note: Note


class Evidence(Command):
    receipt_sha: Hash
    settled_micros: Money | None = None


class Delete(Command):
    confirm_name: Text


class Receipt(BaseModel):
    resource_id: str
    revision: int
    job_ids: list[str]
    event_cursor: int
    conflicts: dict[str, str] = {}


class TrackingPlanResponse(Receipt):
    helper_id: ID
