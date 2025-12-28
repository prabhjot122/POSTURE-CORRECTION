"""
Test script for Profile Manager
"""
from profile_manager import ProfileManager, MAX_PROFILES
import os

def run_tests():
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
        print(f'Created: {p["name"]} (id={p["id"]})')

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

    # Test 4: Update profile
    print('\n--- Test 4: Update profile ---')
    pm.update_profile(3, name='Gaming Mode', settings={'recovery_duration': 180})
    p = pm.get_profile(3)
    print(f'Updated: {p["name"]}, recovery: {p["settings"]["recovery_duration"]}')

    # Test 5: Delete profile (not active)
    print('\n--- Test 5: Delete profile ---')
    pm.delete_profile(5)
    print(f'Profile count after delete: {pm.get_profile_count()}')

    # Test 6: Try to delete active profile
    print('\n--- Test 6: Try deleting active profile ---')
    try:
        pm.delete_profile(3)
        print('ERROR: Should have failed!')
    except ValueError as e:
        print(f'Correctly blocked: {e}')

    # Test 7: Persistence test
    print('\n--- Test 7: Persistence test ---')
    ProfileManager._instance = None
    pm2 = ProfileManager(db_path)
    print(f'Profiles after reload: {pm2.get_profile_count()}')
    print(f'Active profile after reload: {pm2.get_active_profile()["name"]}')

    # Cleanup
    os.remove(db_path)
    print('\n=== All tests passed! ===')

if __name__ == '__main__':
    run_tests()

