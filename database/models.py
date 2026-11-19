
from sqlalchemy import Column, Integer, String, DateTime, func, ForeignKey
from database.connection import Base


class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, index=True)

    username = Column(String(50), nullable=False)

    email = Column(String(255), unique=True, index=True, nullable=False)

    hashed_password = Column(String(255), nullable=False)

    role = Column(String(20), nullable=False, default="user")

    created_at = Column(
        DateTime(timezone=True),
        server_default=func.now(),
        nullable=False
    )


class Document(Base):
    __tablename__ = "documents"

    id = Column(Integer, primary_key=True, index=True)

    document_id = Column(String(255), unique=True, index=True, nullable=False)
    filename = Column(String(255), nullable=False)

    user_id = Column(Integer, ForeignKey("users.id"), nullable=False, index=True)

    total_chunks = Column(Integer, default=0, nullable=False)

    uploaded_at = Column(DateTime(timezone=True), server_default=func.now(), nullable=False)
    updated_at = Column(DateTime(timezone=True), server_default=func.now(), onupdate=func.now(), nullable=False)

    version = Column(Integer, default=1, nullable=False)

    document_hash = Column(String(64), nullable=False)
