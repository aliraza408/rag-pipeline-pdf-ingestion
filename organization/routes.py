
from fastapi import APIRouter, Depends
from sqlalchemy.orm import Session

from database.connection import get_db
from database.models import Organization
from auth.schemas import OrganizationResponse


router = APIRouter(
    prefix="/organizations",
    tags=["Organizations"]
)


@router.get(
    "/",
    response_model=list[OrganizationResponse]
)
def get_organizations(
    db: Session = Depends(get_db)
):
    organizations = db.query(Organization).all()

    return organizations
