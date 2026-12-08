"""Request and response models for the CellGemma web app API."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator


class PerturbationSpec(BaseModel):
    """One perturbation. Fields used depend on ``type``.

    * drug: name, smiles, concentration, unit (combinations: ``;``-separated lists)
    * knockdown / activation / cytokine: genes (list, or ``+``-separated string)
    * clinical: name
    * raw: text (pre-formatted perturbation text, used verbatim)
    """

    type: Literal["drug", "knockdown", "activation", "cytokine", "clinical", "raw"]
    id: str | None = Field(None, max_length=120)
    name: str | None = Field(None, max_length=500)
    smiles: str | None = Field(None, max_length=2000)
    concentration: float | str | None = None
    unit: str = "uM"
    genes: list[str] | str | None = None
    text: str | None = Field(None, max_length=20000)

    def as_spec(self) -> dict[str, Any]:
        d = self.model_dump(exclude_none=True)
        if isinstance(d.get("genes"), list):
            d["genes"] = "+".join(d["genes"])
        return d


class ControlRef(BaseModel):
    """Which control (unperturbed) profile to use.

    Either a bundled example cell (``decoder`` = tahoe or k562, ``bundled_cell`` = 0-99)
    or one of your uploaded profiles (``control_id``).
    """

    decoder: str | None = Field(None, description="Defaults to the uploaded control's decoder or Tahoe for bundled cells.")
    bundled_cell: int | None = Field(0, ge=0, le=99)
    control_id: str | None = None


class SamplingSpec(BaseModel):
    replicates: int = Field(3, ge=1, le=50)
    max_new_tokens: int = Field(1024, ge=16, le=8192)
    temperature: float = Field(0.7, ge=0.0, le=2.0)
    seed: int | None = None


class PredictRequest(BaseModel):
    perturbation: PerturbationSpec
    control: ControlRef = ControlRef()
    sampling: SamplingSpec = SamplingSpec()
    top: int = Field(50, ge=1, le=2000)
    readout_genes: list[str] = Field(default_factory=list, max_length=50)
    include_vectors: bool = False


class JobRequest(BaseModel):
    name: str = Field("screen", max_length=200)
    perturbations: list[PerturbationSpec] = Field(..., min_length=1)
    control: ControlRef = ControlRef()
    sampling: SamplingSpec = SamplingSpec()
    readout_genes: list[str] = Field(default_factory=list, max_length=50)
    save_vectors: bool = True

    @field_validator("readout_genes")
    @classmethod
    def _upper(cls, v: list[str]) -> list[str]:
        return [g.strip().upper() for g in v if g.strip()]


class JobStatus(BaseModel):
    id: str
    name: str
    status: Literal["queued", "running", "completed", "failed", "cancelled", "interrupted"]
    created_at: str
    started_at: str | None = None
    finished_at: str | None = None
    n_total: int
    n_done: int
    error: str | None = None
    params: dict[str, Any] = Field(default_factory=dict)
    files: list[str] = Field(default_factory=list)
