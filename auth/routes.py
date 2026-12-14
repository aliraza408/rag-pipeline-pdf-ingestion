
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.security import OAuth2PasswordRequestForm
from sqlalchemy.orm import Session
from sqlalchemy.exc import IntegrityError

from database.connection import get_db
from database.models import User, Organization

from auth.auth import (
    hash_password,
    verify_password,
    create_access_token
)

from rag.weaviate_vector_store import (
    create_organization_tenants,
    collection as weaviate_collection
)

from auth.schemas import (
    AdminRegister,
    UserRegister,
    UserResponse,
    TokenResponse
)

from auth.dependencies import get_current_user


router = APIRouter(
    prefix="/auth",
    tags=["Authentication"]
)


def cleanup_new_tenant(tenant_name, tenant_existed_before):
    """
    Remove a tenant created during a registration attempt
    if the PostgreSQL transaction fails.
    """

    if tenant_existed_before or not tenant_name:
        return

    try:
        existing_tenants = weaviate_collection.tenants.get()

        if tenant_name in existing_tenants:
            weaviate_collection.tenants.remove([tenant_name])
            print(f"Cleaned up Weaviate tenant: {tenant_name}")

    except Exception as exc:
        print(
            f"WARNING: Could not clean up tenant "
            f"{tenant_name}: {exc}"
        )


# 1. Admin Registration
# Create a new organization and first Admin

@router.post(
    "/register/admin",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED
)
def register_admin(
    user_data: AdminRegister,
    db: Session = Depends(get_db)
):

    # Check whether email already exists
    existing_user = db.query(User).filter(
        User.email == user_data.email
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already registered."
        )

    tenant_name = None
    tenant_existed_before = False
    database_committed = False

    try:

        # 1. Create a new organization in PostgreSQL
        new_organization = Organization(
            name=user_data.organization_name
        )

        db.add(new_organization)

        # Generate organization ID
        db.flush()

        organization_id = new_organization.id
        tenant_name = f"org_{organization_id}"

        # 2. Create the first user as Admin
        new_admin = User(
            username=user_data.username,
            email=user_data.email,
            hashed_password=hash_password(user_data.password),
            role="admin",
            organization_id=organization_id
        )

        db.add(new_admin)

        # Validate PostgreSQL records before creating tenant
        db.flush()

        # 3. Check whether the Weaviate tenant already exists
        existing_tenants = weaviate_collection.tenants.get()

        tenant_existed_before = (
            tenant_name in existing_tenants
        )

        # 4. Create organization tenant in Weaviate
        if not tenant_existed_before:

            create_organization_tenants(
                [organization_id]
            )

        # 5. Commit organization and admin together
        db.commit()
        database_committed = True

        db.refresh(new_admin)

        print("\n========== ADMIN REGISTRATION ==========")
        print("Organization ID:", organization_id)
        print("Organization Name:", new_organization.name)
        print("Admin User ID:", new_admin.id)
        print("Admin Email:", new_admin.email)
        print("Weaviate Tenant:", tenant_name)
        print("Registration successful!")
        print("========================================\n")

        return new_admin

    except IntegrityError:

        db.rollback()

        if not database_committed:
            cleanup_new_tenant(
                tenant_name,
                tenant_existed_before
            )

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=(
                "Email already registered or database constraint violated."
            )
        )

    except Exception as exc:

        db.rollback()

        if not database_committed:
            cleanup_new_tenant(
                tenant_name,
                tenant_existed_before
            )

        print("Admin registration failed:", exc)

        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail=(
                "Registration could not be completed. "
                "Please try again."
            )
        )


# 2. User Registration
# Join an existing organization

@router.post(
    "/register/user",
    response_model=UserResponse,
    status_code=status.HTTP_201_CREATED
)
def register_user(
    user_data: UserRegister,
    db: Session = Depends(get_db)
):

    # Check whether email already exists
    existing_user = db.query(User).filter(
        User.email == user_data.email
    ).first()

    if existing_user:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already registered."
        )

    # Check whether selected organization exists
    organization = db.query(Organization).filter(
        Organization.id == user_data.organization_id
    ).first()

    if organization is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="Selected organization does not exist."
        )

    try:
        # Create user inside the selected organization
        new_user = User(
            username=user_data.username,
            email=user_data.email,
            hashed_password=hash_password(user_data.password),
            role="user",
            organization_id=organization.id
        )

        db.add(new_user)
        db.commit()
        db.refresh(new_user)

        return new_user

    except IntegrityError:
        db.rollback()

        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail="Email already registered or database constraint violated."
        )


# 3. User Login

@router.post(
    "/login",
    response_model=TokenResponse
)
def login_user(
    form_data: OAuth2PasswordRequestForm = Depends(),
    db: Session = Depends(get_db)
):

    user = db.query(User).filter(
        User.email == form_data.username
    ).first()

    if not user or not verify_password(
        form_data.password,
        user.hashed_password
    ):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"}
        )

    access_token = create_access_token(user.id)

    return {
        "access_token": access_token,
        "token_type": "bearer"
    }


# 4. Get Current User

@router.get(
    "/me",
    response_model=UserResponse
)
def get_me(
    current_user: User = Depends(get_current_user)
):
    return current_user
