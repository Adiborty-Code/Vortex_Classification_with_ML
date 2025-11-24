import numpy as np

def add_physics_features(df):
    df = df.copy()
    # distances
    df['dist_center_A'] = np.sqrt((df['tip_a_x'] - df['center_x'])**2 + (df['tip_a_y'] - df['center_y'])**2)
    df['dist_center_B'] = np.sqrt((df['tip_b_x'] - df['center_x'])**2 + (df['tip_b_y'] - df['center_y'])**2)
    df['avg_radius'] = (df['dist_center_A'] + df['dist_center_B']) / 2.0
    df['asymmetry'] = np.abs(df['dist_center_A'] - df['dist_center_B'])
    df['tip_to_tip_dist'] = np.sqrt((df['tip_a_x'] - df['tip_b_x'])**2 + (df['tip_a_y'] - df['tip_b_y'])**2)
    # angles
    df['angle_center_A'] = np.degrees(np.arctan2(df['tip_a_y'] - df['center_y'], df['tip_a_x'] - df['center_x']))
    df['angle_center_B'] = np.degrees(np.arctan2(df['tip_b_y'] - df['center_y'], df['tip_b_x'] - df['center_x']))
    df['spread'] = df['tip_to_tip_dist'] + df['avg_radius']
    # if time available
    if 'time' in df.columns and 'angle' in df.columns:
        df = df.sort_values('time').reset_index(drop=True)
        df['angular_velocity'] = df['angle'].diff() / df['time'].diff()
        df['angular_velocity'] = df['angular_velocity'].fillna(0.0)
    return df