"""
Authentication Module
Handles JWT authentication and user management
"""

from datetime import datetime, timedelta
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import OAuth2PasswordBearer
from pydantic import BaseModel
from jose import JWTError, jwt
import hashlib

from config import SECRET_KEY, ALGORITHM, ACCESS_TOKEN_EXPIRE_MINUTES

# ---------------------------
# Simple Password Hashing (SHA256 + Salt)
# ---------------------------
def hash_password(password: str) -> str:
    """Hash password using SHA256 with salt"""
    salt = "kelompok5_salt_2024"
    return hashlib.sha256(f"{salt}{password}".encode()).hexdigest()

def verify_password(plain_password: str, hashed_password: str) -> bool:
    """Verify a password against a hash"""
    return hash_password(plain_password) == hashed_password

# ---------------------------
# OAuth2 Scheme
# ---------------------------
oauth2_scheme = OAuth2PasswordBearer(tokenUrl="/api/login", auto_error=False)

# ---------------------------
# Pydantic Models
# ---------------------------

class Token(BaseModel):
    access_token: str
    token_type: str


class TokenData(BaseModel):
    username: Optional[str] = None


class User(BaseModel):
    username: str
    email: Optional[str] = None
    full_name: Optional[str] = None
    disabled: Optional[bool] = None
    role: str = "user"


class UserInDB(User):
    hashed_password: str


# ---------------------------
# User Database (Demo - use real DB in production)
# ---------------------------
fake_users_db = {
    "admin": {
        "username": "admin",
        "full_name": "Admin User",
        "email": "admin@kelompok5.com",
        "hashed_password": hash_password("admin123"),
        "disabled": False,
        "role": "admin"
    },
    "Adib": {
        "username": "Adib",
        "full_name": "Adib",
        "email": "adib@kelompok5.com",
        "hashed_password": hash_password("Adib123"),
        "disabled": False,
        "role": "user"
    },
    "Ashrul": {
        "username": "Ashrul",
        "full_name": "Ashrul",
        "email": "ashrul@kelompok5.com",
        "hashed_password": hash_password("Ashrul123"),
        "disabled": False,
        "role": "user"
    },
    "Fabian": {
        "username": "Fabian",
        "full_name": "Fabian",
        "email": "fabian@kelompok5.com",
        "hashed_password": hash_password("Fabian123"),
        "disabled": False,
        "role": "user"
    },
    "Fiera": {
        "username": "Fiera",
        "full_name": "Fiera",
        "email": "fiera@kelompok5.com",
        "hashed_password": hash_password("Fiera123"),
        "disabled": False,
        "role": "user"
    },
    "Luqman": {
        "username": "Luqman",
        "full_name": "Luqman",
        "email": "luqman@kelompok5.com",
        "hashed_password": hash_password("Luqman123"),
        "disabled": False,
        "role": "user"
    },
    "Rifqi": {
        "username": "Rifqi",
        "full_name": "Rifqi",
        "email": "rifqi@kelompok5.com",
        "hashed_password": hash_password("Rifqi123"),
        "disabled": False,
        "role": "user"
    },
    "Valentina": {
        "username": "Valentina",
        "full_name": "Valentina",
        "email": "valentina@kelompok5.com",
        "hashed_password": hash_password("Valentina123"),
        "disabled": False,
        "role": "user"
    },
    "Adri": {
        "username": "Adri",
        "full_name": "Adri",
        "email": "adri@kelompok5.com",
        "hashed_password": hash_password("Adri123"),
        "disabled": False,
        "role": "user"
    },
    "Dika": {
        "username": "Dika",
        "full_name": "Dika",
        "email": "dika@kelompok5.com",
        "hashed_password": hash_password("Dika123"),
        "disabled": False,
        "role": "user"
    },
    "Ferdyan": {
        "username": "Ferdyan",
        "full_name": "Ferdyan",
        "email": "ferdyan@kelompok5.com",
        "hashed_password": hash_password("Ferdyan123"),
        "disabled": False,
        "role": "user"
    },
    "Hizkia": {
        "username": "Hizkia",
        "full_name": "Hizkia",
        "email": "hizkia@kelompok5.com",
        "hashed_password": hash_password("Hizkia123"),
        "disabled": False,
        "role": "user"
    },
    "Nabel": {
        "username": "Nabel",
        "full_name": "Nabel",
        "email": "nabel@kelompok5.com",
        "hashed_password": hash_password("Nabel123"),
        "disabled": False,
        "role": "user"
    },
    "Satria": {
        "username": "Satria",
        "full_name": "Satria",
        "email": "satria@kelompok5.com",
        "hashed_password": hash_password("Satria123"),
        "disabled": False,
        "role": "user"
    },
    "Zaki": {
        "username": "Zaki",
        "full_name": "Zaki",
        "email": "zaki@kelompok5.com",
        "hashed_password": hash_password("Zaki123"),
        "disabled": False,
        "role": "user"
    }
}


# ---------------------------
# Authentication Functions
# ---------------------------

def get_password_hash(password: str) -> str:
    """Hash a password"""
    return hash_password(password)


def get_user(db: dict, username: str) -> Optional[UserInDB]:
    """Get user from database"""
    if username in db:
        user_dict = db[username]
        return UserInDB(**user_dict)
    return None


def authenticate_user(db: dict, username: str, password: str):
    """Authenticate a user"""
    user = get_user(db, username)
    if not user:
        return False
    if not verify_password(password, user.hashed_password):
        return False
    return user


def create_access_token(data: dict, expires_delta: Optional[timedelta] = None) -> str:
    """Create a JWT access token"""
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt


# ---------------------------
# Dependency Functions
# ---------------------------

async def get_current_user(token: str = Depends(oauth2_scheme)) -> Optional[User]:
    """Get current user from JWT token (optional authentication)"""
    if token is None:
        return None
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            return None
        token_data = TokenData(username=username)
    except JWTError:
        return None
    user = get_user(fake_users_db, username=token_data.username)
    if user is None:
        return None
    return user


async def get_current_active_user(token: str = Depends(oauth2_scheme)) -> User:
    """Get current active user (required authentication)"""
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    if token is None:
        raise credentials_exception
    try:
        payload = jwt.decode(token, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
        token_data = TokenData(username=username)
    except JWTError:
        raise credentials_exception
    user = get_user(fake_users_db, username=token_data.username)
    if user is None:
        raise credentials_exception
    if user.disabled:
        raise HTTPException(status_code=400, detail="Inactive user")
    return user
