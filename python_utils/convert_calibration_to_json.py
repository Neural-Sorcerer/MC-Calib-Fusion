import argparse
import json
from pathlib import Path

import yaml

# Define a custom constructor for !!opencv-matrix
def opencv_matrix_constructor(loader, node):
    mapping = loader.construct_mapping(node, deep=True)
    
    rows = mapping.get('rows')
    cols = mapping.get('cols')
    data = mapping.get('data')
    
    # Check if we have valid matrix data
    if rows is not None and cols is not None and data is not None:
        # If it's a 2D matrix (rows > 1 and cols > 1), reshape it
        if rows > 1 and cols > 1:
            matrix = []
            for r in range(rows):
                start = r * cols
                end = start + cols
                row_data = data[start:end]
                matrix.append(row_data)
            return matrix
        # For vectors (1xN or Nx1), just return the flat list or maybe a single list?
        # User asked for "structural way", usually vectors are just lists in JSON.
        # Let's keep it simple: flat list for vectors, nested for matrices.
        else:
            return data
            
    return mapping

# Register the constructor
yaml.add_constructor('tag:yaml.org,2002:opencv-matrix', opencv_matrix_constructor)

def convert_yaml_to_json(yaml_path, json_path):
    print(f"Reading {yaml_path}...")
    try:
        with open(yaml_path, 'r') as f:
            lines = f.readlines()
        
        # Skip the first line if it is an OpenCV YAML directive
        if lines and lines[0].strip().startswith('%YAML'):
            lines = lines[1:]
            
        content = "".join(lines)
        data = yaml.full_load(content)
            
        print(f"Converting to JSON...")
        with open(json_path, 'w') as f:
            json.dump(data, f, indent=4)
            
        print(f"Saved to {json_path}")
        
    except FileNotFoundError:
        print(f"Error: File not found at {yaml_path}")
    except Exception as e:
        print(f"Error converting file: {e}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Convert a calibration result from YAML to JSON")
    parser.add_argument("yaml_file", type=Path, help="Path to calibrated_cameras_data.yml")
    parser.add_argument("-o", "--output", type=Path, help="Path to the JSON file (default: next to the YAML file)")
    args = parser.parse_args()
    convert_yaml_to_json(args.yaml_file, args.output or args.yaml_file.with_suffix(".json"))
