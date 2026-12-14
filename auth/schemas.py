
from pydantic import BaseModel, EmailStr, Field, ConfigDict, field_validator


# Admin Registration Request
class AdminRegister(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)

    @field_validator("password")
    @classmethod
    def validate_password(cls, value):
        if not any(char.isalpha() for char in value):
            raise ValueError("Password must contain at least one letter.")

        if not any(char.isdigit() for char in value):
            raise ValueError("Password must contain at least one number.")

        return value
    organization_name: str = Field(min_length=2, max_length=150)


# User Registration Request
class UserRegister(BaseModel):
    username: str = Field(min_length=3, max_length=50)
    email: EmailStr
    password: str = Field(min_length=8, max_length=128)

    @field_validator("password")
    @classmethod
    def validate_password(cls, value):
        if not any(char.isalpha() for char in value):
            raise ValueError("Password must contain at least one letter.")

        if not any(char.isdigit() for char in value):
            raise ValueError("Password must contain at least one number.")

        return value
    organization_id: int = Field(gt=0)


# Login Request
class UserLogin(BaseModel):
    email: EmailStr
    password: str


# Organization Response
class OrganizationResponse(BaseModel):
    id: int
    name: str

    model_config = ConfigDict(from_attributes=True)


# User Response
class UserResponse(BaseModel):
    id: int
    username: str
    email: EmailStr
    role: str
    organization_id: int

    model_config = ConfigDict(from_attributes=True)


# JWT Response
class TokenResponse(BaseModel):
    access_token: str
    token_type: str = "bearer"
