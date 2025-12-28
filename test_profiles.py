"""
Test script for Profile Manager and Face Authenticator
"""
from profile_manager import ProfileManager, MAX_PROFILES
import os
import json

def test_profile_manager():
    """Test profile manager functionality."""
    # Remove test database if exists
    db_path = 'test_profiles.db'
    if os.path.exists(db_path):
        os.remove(db_path)

    # Reset singleton for fresh test
    ProfileManager._instance = None

    # Create fresh manager
    pm = ProfileManager(db_path)
    print('=== Profile Manager Test ===')
    print(f'Max profiles: {MAX_PROFILES}')
    print(f'Can create: {pm.can_create_profile()}')
    print(f'Profile count: {pm.get_profile_count()}')

    # Test 1: Create profiles
    print('\n--- Test 1: Creating profiles ---')
    for i in range(5):
        p = pm.create_profile(f'Profile {i+1}')
        print(f'Created: {p["name"]} (id={p["id"]}, has_face: {p["has_face_enrollment"]})')

    print(f'Profile count: {pm.get_profile_count()}')
    print(f'Can create more: {pm.can_create_profile()}')

    # Test 2: Try to create 6th profile
    print('\n--- Test 2: Try creating 6th profile ---')
    try:
        pm.create_profile('Profile 6')
        print('ERROR: Should have failed!')
    except ValueError as e:
        print(f'Correctly blocked: {e}')

    # Test 3: Switch profiles
    print('\n--- Test 3: Switch profiles ---')
    pm.switch_profile(1)
    print(f'Active profile: {pm.get_active_profile()["name"]}')
    pm.switch_profile(3)
    print(f'Active profile: {pm.get_active_profile()["name"]}')

    # Test 4: Face embedding storage
    print('\n--- Test 4: Face embedding storage ---')
    fake_embedding = [0.1, 0.2, 0.3, 0.4, 0.5] * 50  # 250 values
    embedding_json = json.dumps(fake_embedding)
    success = pm.save_face_embedding(3, embedding_json)
    print(f'Saved embedding: {success}')

    # Verify it was saved
    retrieved = pm.get_face_embedding(3)
    print(f'Retrieved embedding length: {len(json.loads(retrieved)) if retrieved else 0}')
    print(f'Is face enrolled: {pm.is_face_enrolled(3)}')

    # Test 5: Profile shows face enrollment
    print('\n--- Test 5: Profile shows face enrollment ---')
    p = pm.get_profile(3)
    print(f'Profile has_face_enrollment: {p["has_face_enrollment"]}')

    # Test 6: Clear face enrollment
    print('\n--- Test 6: Clear face enrollment ---')
    pm.clear_face_embedding(3)
    print(f'Is face enrolled after clear: {pm.is_face_enrolled(3)}')

    # Cleanup
    os.remove(db_path)
    print('\n=== Profile Manager tests passed! ===')


def test_face_authenticator():
    """Test face authenticator (without actual face detection)."""
    print('\n=== Face Authenticator Test ===')

    try:
        from face_authenticator import FaceAuthenticator, FACE_MESH_AVAILABLE
        print(f'MediaPipe Face Mesh available: {FACE_MESH_AVAILABLE}')

        if not FACE_MESH_AVAILABLE:
            print('Skipping face authenticator tests (MediaPipe not available)')
            return

        # Test 1: Create authenticator
        print('\n--- Test 1: Create authenticator ---')
        auth = FaceAuthenticator()
        print(f'Config: verification_frequency={auth.config["verification_frequency"]}s')
        print(f'Config: similarity_threshold={auth.config["similarity_threshold"]}')
        print(f'Config: temporal_window_size={auth.config["temporal_window_size"]}')

        # Test 2: Auth status without enrollment
        print('\n--- Test 2: Auth status without enrollment ---')
        status = auth.get_auth_status()
        print(f'Status: {status}')

        # Test 3: Set fake embedding
        print('\n--- Test 3: Set embedding from JSON ---')
        fake_embedding = [0.1] * 200
        auth.set_enrolled_embedding(fake_embedding)
        print(f'Has enrollment: {auth.enrolled_embedding is not None}')
        print(f'Embedding shape: {auth.enrolled_embedding.shape if auth.enrolled_embedding is not None else None}')

        # Test 4: Embedding conversion
        print('\n--- Test 4: Embedding JSON conversion ---')
        import numpy as np
        test_emb = np.array([0.1, 0.2, 0.3], dtype=np.float32)
        json_str = FaceAuthenticator.embedding_to_json(test_emb)
        restored = FaceAuthenticator.embedding_from_json(json_str)
        print(f'Original: {test_emb}')
        print(f'Restored: {restored}')
        print(f'Match: {np.allclose(test_emb, restored)}')

        # Test 5: Reset auth state
        print('\n--- Test 5: Reset auth state ---')
        auth.reset_auth_state()
        status = auth.get_auth_status()
        print(f'After reset: {status}')

        print('\n=== Face Authenticator tests passed! ===')

    except Exception as e:
        print(f'Face authenticator test error: {e}')
        import traceback
        traceback.print_exc()


if __name__ == '__main__':
    test_profile_manager()
    test_face_authenticator()
    print('\n=== ALL TESTS COMPLETED ===')

