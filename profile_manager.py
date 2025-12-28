"""
Profile Management System for Posture Detection
Supports up to 5 user profiles with individual settings.
Uses SQLite for persistence.
"""

import sqlite3
import json
import os
from datetime import datetime
from threading import Lock
from typing import Optional, Dict, List, Any

# Default profile settings
DEFAULT_PROFILE_SETTINGS = {
    "slot_duration": 10.0,           # seconds per posture slot
    "warning_window_slots": 12,       # slots for 2-min warning window
    "recovery_duration": 300.0,       # 5 minutes recovery period
    "alarm_enabled": True,            # enable/disable alarm notifications
    "alarm_sensitivity": "medium",    # low, medium, high
    "target_posture_percent": 80,     # target correct posture percentage
    "notification_sound": True,       # enable sound notifications
    "notification_vibration": True,   # enable vibration on mobile
    "theme": "light",                 # UI theme preference
}

MAX_PROFILES = 5
DATABASE_FILE = "profiles.db"


class ProfileManager:
    """
    Manages user profiles for the posture detection system.
    Provides CRUD operations, profile switching, and settings persistence.
    """
    
    _instance = None
    _lock = Lock()
    
    def __new__(cls, db_path: str = DATABASE_FILE):
        """Singleton pattern to ensure one instance across the system."""
        if cls._instance is None:
            with cls._lock:
                if cls._instance is None:
                    cls._instance = super().__new__(cls)
                    cls._instance._initialized = False
        return cls._instance
    
    def __init__(self, db_path: str = DATABASE_FILE):
        """Initialize the profile manager with SQLite database."""
        if self._initialized:
            return
            
        self.db_path = db_path
        self.active_profile_id: Optional[int] = None
        self.active_profile: Optional[Dict] = None
        self._callbacks: List[callable] = []
        
        # Initialize database
        self._init_database()
        
        # Load active profile
        self._load_active_profile()
        
        self._initialized = True
    
    def _get_connection(self) -> sqlite3.Connection:
        """Get a database connection with row factory."""
        conn = sqlite3.connect(self.db_path)
        conn.row_factory = sqlite3.Row
        return conn
    
    def _init_database(self):
        """Create database tables if they don't exist."""
        conn = self._get_connection()
        cursor = conn.cursor()

        # Profiles table with face_embedding support
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS profiles (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                name TEXT NOT NULL UNIQUE,
                settings TEXT NOT NULL,
                face_embedding TEXT,
                is_active INTEGER DEFAULT 0,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL
            )
        ''')

        # Migration: Add face_embedding column if it doesn't exist
        cursor.execute("PRAGMA table_info(profiles)")
        columns = [col[1] for col in cursor.fetchall()]
        if 'face_embedding' not in columns:
            cursor.execute('ALTER TABLE profiles ADD COLUMN face_embedding TEXT')

        # System settings table (for active profile tracking)
        cursor.execute('''
            CREATE TABLE IF NOT EXISTS system_settings (
                key TEXT PRIMARY KEY,
                value TEXT NOT NULL
            )
        ''')

        conn.commit()
        conn.close()
    
    def _load_active_profile(self):
        """Load the currently active profile from database."""
        conn = self._get_connection()
        cursor = conn.cursor()
        
        # Get active profile ID from system settings
        cursor.execute("SELECT value FROM system_settings WHERE key = 'active_profile_id'")
        row = cursor.fetchone()
        
        if row:
            profile_id = int(row['value'])
            cursor.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,))
            profile_row = cursor.fetchone()
            if profile_row:
                self.active_profile_id = profile_row['id']
                self.active_profile = self._row_to_dict(profile_row)
        
        conn.close()
    
    def _row_to_dict(self, row: sqlite3.Row) -> Dict:
        """Convert a database row to a profile dictionary."""
        result = {
            "id": row['id'],
            "name": row['name'],
            "settings": json.loads(row['settings']),
            "is_active": bool(row['is_active']),
            "created_at": row['created_at'],
            "updated_at": row['updated_at'],
            "has_face_enrollment": False
        }
        # Check if face_embedding column exists and has data
        try:
            face_embedding = row['face_embedding']
            result['has_face_enrollment'] = face_embedding is not None and len(face_embedding) > 0
            # Don't include raw embedding in dict for security - use separate method
        except (KeyError, IndexError):
            pass
        return result
    
    def _notify_callbacks(self):
        """Notify all registered callbacks about profile change."""
        for callback in self._callbacks:
            try:
                callback(self.active_profile)
            except Exception as e:
                print(f"Profile callback error: {e}")
    
    def register_callback(self, callback: callable):
        """Register a callback to be notified on profile changes."""
        if callback not in self._callbacks:
            self._callbacks.append(callback)
    
    def unregister_callback(self, callback: callable):
        """Remove a registered callback."""
        if callback in self._callbacks:
            self._callbacks.remove(callback)
    
    def get_profile_count(self) -> int:
        """Get the current number of profiles."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM profiles")
        count = cursor.fetchone()['count']
        conn.close()
        return count

    def has_any_complete_profile(self) -> bool:
        """Check if there's at least one profile with face enrolled."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT COUNT(*) as count FROM profiles WHERE face_embedding IS NOT NULL")
        count = cursor.fetchone()['count']
        conn.close()
        return count > 0
    
    def can_create_profile(self) -> bool:
        """Check if a new profile can be created (max 5)."""
        return self.get_profile_count() < MAX_PROFILES
    
    def get_all_profiles(self) -> List[Dict]:
        """Get all profiles."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM profiles ORDER BY id")
        profiles = [self._row_to_dict(row) for row in cursor.fetchall()]
        conn.close()
        return profiles

    def get_profile(self, profile_id: int) -> Optional[Dict]:
        """Get a specific profile by ID."""
        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("SELECT * FROM profiles WHERE id = ?", (profile_id,))
        row = cursor.fetchone()
        conn.close()
        return self._row_to_dict(row) if row else None

    def create_profile(self, name: str, settings: Optional[Dict] = None) -> Dict:
        """
        Create a new profile.
        Raises ValueError if max profiles reached or name exists.
        """
        if not self.can_create_profile():
            raise ValueError(f"Maximum of {MAX_PROFILES} profiles allowed")

        if not name or not name.strip():
            raise ValueError("Profile name cannot be empty")

        name = name.strip()

        # Merge with default settings
        profile_settings = DEFAULT_PROFILE_SETTINGS.copy()
        if settings:
            profile_settings.update(settings)

        now = datetime.now().isoformat()

        conn = self._get_connection()
        cursor = conn.cursor()

        try:
            cursor.execute('''
                INSERT INTO profiles (name, settings, is_active, created_at, updated_at)
                VALUES (?, ?, 0, ?, ?)
            ''', (name, json.dumps(profile_settings), now, now))
            conn.commit()
            profile_id = cursor.lastrowid
        except sqlite3.IntegrityError:
            conn.close()
            raise ValueError(f"Profile name '{name}' already exists")

        conn.close()
        return self.get_profile(profile_id)

    def update_profile(self, profile_id: int, name: Optional[str] = None,
                       settings: Optional[Dict] = None) -> Dict:
        """Update an existing profile's name and/or settings."""
        profile = self.get_profile(profile_id)
        if not profile:
            raise ValueError(f"Profile with ID {profile_id} not found")

        conn = self._get_connection()
        cursor = conn.cursor()
        now = datetime.now().isoformat()

        # Update name if provided
        if name is not None:
            name = name.strip()
            if not name:
                raise ValueError("Profile name cannot be empty")
            try:
                cursor.execute(
                    "UPDATE profiles SET name = ?, updated_at = ? WHERE id = ?",
                    (name, now, profile_id)
                )
            except sqlite3.IntegrityError:
                conn.close()
                raise ValueError(f"Profile name '{name}' already exists")

        # Update settings if provided
        if settings is not None:
            # Merge with existing settings
            current_settings = profile['settings']
            current_settings.update(settings)
            cursor.execute(
                "UPDATE profiles SET settings = ?, updated_at = ? WHERE id = ?",
                (json.dumps(current_settings), now, profile_id)
            )

        conn.commit()
        conn.close()

        # Reload active profile if it was updated
        if self.active_profile_id == profile_id:
            self._load_active_profile()
            self._notify_callbacks()

        return self.get_profile(profile_id)

    def delete_profile(self, profile_id: int) -> bool:
        """Delete a profile. Cannot delete active profile."""
        if self.active_profile_id == profile_id:
            raise ValueError("Cannot delete the active profile. Switch to another profile first.")

        conn = self._get_connection()
        cursor = conn.cursor()
        cursor.execute("DELETE FROM profiles WHERE id = ?", (profile_id,))
        deleted = cursor.rowcount > 0
        conn.commit()
        conn.close()
        return deleted

    def switch_profile(self, profile_id: int) -> Dict:
        """Switch to a different profile."""
        profile = self.get_profile(profile_id)
        if not profile:
            raise ValueError(f"Profile with ID {profile_id} not found")

        conn = self._get_connection()
        cursor = conn.cursor()

        # Update active status in profiles table
        cursor.execute("UPDATE profiles SET is_active = 0")
        cursor.execute("UPDATE profiles SET is_active = 1 WHERE id = ?", (profile_id,))

        # Update system settings
        cursor.execute('''
            INSERT OR REPLACE INTO system_settings (key, value)
            VALUES ('active_profile_id', ?)
        ''', (str(profile_id),))

        conn.commit()
        conn.close()

        # Update internal state
        self.active_profile_id = profile_id
        self.active_profile = self.get_profile(profile_id)

        # Notify callbacks
        self._notify_callbacks()

        print(f"Switched to profile: {self.active_profile['name']}")
        return self.active_profile

    def get_active_profile(self) -> Optional[Dict]:
        """Get the currently active profile."""
        return self.active_profile

    def get_active_settings(self) -> Dict:
        """Get settings from active profile, or defaults if none active."""
        if self.active_profile:
            return self.active_profile['settings']
        return DEFAULT_PROFILE_SETTINGS.copy()

    def get_setting(self, key: str, default: Any = None) -> Any:
        """Get a specific setting value from active profile."""
        settings = self.get_active_settings()
        return settings.get(key, default)

    # ==========================================
    # FACE ENROLLMENT METHODS
    # ==========================================

    def save_face_embedding(self, profile_id: int, embedding_json: str) -> bool:
        """
        Save face embedding data for a profile.

        Args:
            profile_id: The profile ID to update
            embedding_json: JSON string of the face embedding array

        Returns:
            True if successful, False otherwise
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        now = datetime.utcnow().isoformat()
        cursor.execute('''
            UPDATE profiles
            SET face_embedding = ?, updated_at = ?
            WHERE id = ?
        ''', (embedding_json, now, profile_id))

        success = cursor.rowcount > 0
        conn.commit()
        conn.close()

        # Refresh active profile if this is the active one
        if self.active_profile_id == profile_id:
            self._load_active_profile()

        return success

    def get_face_embedding(self, profile_id: int) -> Optional[str]:
        """
        Get face embedding JSON for a profile.

        Args:
            profile_id: The profile ID to get embedding for

        Returns:
            JSON string of face embedding or None if not enrolled
        """
        conn = self._get_connection()
        cursor = conn.cursor()

        cursor.execute("SELECT face_embedding FROM profiles WHERE id = ?", (profile_id,))
        row = cursor.fetchone()
        conn.close()

        if row and row['face_embedding']:
            return row['face_embedding']
        return None

    def clear_face_embedding(self, profile_id: int) -> bool:
        """
        Clear face embedding for a profile (un-enroll face).

        Args:
            profile_id: The profile ID to clear

        Returns:
            True if successful
        """
        return self.save_face_embedding(profile_id, None)

    def get_active_face_embedding(self) -> Optional[str]:
        """Get face embedding for the currently active profile."""
        if self.active_profile_id is None:
            return None
        return self.get_face_embedding(self.active_profile_id)

    def is_face_enrolled(self, profile_id: int) -> bool:
        """Check if a profile has a face enrolled."""
        embedding = self.get_face_embedding(profile_id)
        return embedding is not None and len(embedding) > 0

    def is_profile_complete(self, profile_id: int) -> bool:
        """
        Check if a profile is complete (has face enrolled).
        In the new state machine, face enrollment is mandatory.

        Args:
            profile_id: The profile ID to check

        Returns:
            True if profile exists and has face enrolled
        """
        profile = self.get_profile(profile_id)
        if not profile:
            return False
        return self.is_face_enrolled(profile_id)

    def get_complete_profiles(self) -> List[Dict]:
        """
        Get all profiles that have face enrollment completed.

        Returns:
            List of complete profiles
        """
        all_profiles = self.get_all_profiles()
        return [p for p in all_profiles if p.get('has_face_enrollment', False)]

    def has_any_complete_profile(self) -> bool:
        """Check if there's at least one complete profile."""
        return len(self.get_complete_profiles()) > 0

    def reset_all_profiles(self) -> bool:
        """
        Delete all profiles and their data.
        This is used for system reset functionality.

        Returns:
            True if successful
        """
        try:
            conn = self._get_connection()
            cursor = conn.cursor()

            # Delete all profiles
            cursor.execute("DELETE FROM profiles")
            conn.commit()
            conn.close()

            # Reset active profile
            self.active_profile_id = None
            self.active_profile = None

            # Notify callbacks
            for callback in self._callbacks:
                try:
                    callback(None)
                except Exception as e:
                    print(f"Error in profile callback: {e}")

            print("All profiles deleted - system reset complete")
            return True
        except Exception as e:
            print(f"Error resetting profiles: {e}")
            return False

    def get_first_incomplete_profile(self) -> Optional[Dict]:
        """
        Get the first profile that doesn't have face enrolled.
        Useful for resuming signup after interruption.

        Returns:
            Profile dict or None
        """
        all_profiles = self.get_all_profiles()
        for p in all_profiles:
            if not p.get('has_face_enrollment', False):
                return p
        return None


# Convenience function to get the singleton instance
def get_profile_manager(db_path: str = DATABASE_FILE) -> ProfileManager:
    """Get the ProfileManager singleton instance."""
    return ProfileManager(db_path)

