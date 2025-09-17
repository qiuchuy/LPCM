#!/usr/bin/env python3
"""
LLM-based source code transformation script for NPU function templates.
Reads input JSON files, uses LLM to rewrite source code files based on function names,
and outputs transformed code in output.json format.
"""

import json
import os
from pathlib import Path
from typing import Dict, List, Any, Optional
from datetime import datetime
from litellm import completion

class NPUTransformer:
    """Transforms source code files using LLM based on NPU function templates."""

    def __init__(
        self,
        template_file: str = "example/template.json",
        output_template_file: str = "example/output.json",
    ):
        """Initialize the transformer with NPU templates."""
        self.template_file = template_file
        self.templates = self._load_templates()
        self.output_template_file = output_template_file
        self.output_templates = self._load_output_templates()

    def _load_templates(self) -> Dict[str, Any]:
        """Load NPU function templates from template.json."""
        try:
            with open(self.template_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            raise RuntimeError(f"Template file {self.template_file} not found.")

    def _load_output_templates(self) -> Dict[str, Any]:
        """Load output templates from output.json."""
        try:
            with open(self.output_template_file, "r", encoding="utf-8") as f:
                return json.load(f)
        except FileNotFoundError:
            raise RuntimeError(
                f"Output template file {self.output_template_file} not found."
            )

    def _create_prompt(self, input_data: Dict[str, Any]) -> str:
        """Create a prompt for the LLM to transform the source code."""
        partition_solution = input_data.get("partition_solution", {})
        source_code_files = input_data.get("source_code_files", {})

        # Get function names that need to be transformed
        coprocessor_functions = partition_solution.get("coprocessor_functions", [])
        function_names = [func.get("function_name") for func in coprocessor_functions]

        # Get source code content
        source_code_content = ""
        for filename, file_info in source_code_files.items():
            source_code_content += f"// File: {filename}\n"
            source_code_content += file_info.get("content", "") + "\n\n"

        templates_info = self.templates["api_templates"]["npu_template"]

        prompt = f"""
You are a code transformation expert. Your task is to transform C source code to use NPU (Neural Processing Unit) coprocessor functions.

Input source code:
{source_code_content}

Functions that need to be optimized with NPU:
{function_names}

Available NPU templates:
{templates_info}

Transformation requirements:
1. Replace the specified functions with NPU API calls
2. Add necessary header includes for NPU runtime
3. Replace malloc/free with coprocessor_alloc/coprocessor_free for NPU data
4. Add coprocessor_sync() calls after NPU operations if needed
5. Keep the overall program structure and logic intact
6. Ensure the transformed code is valid C code
7. Rewrite in function-level granularity, do not try to replace the underlying implementation of the replaced functions (so you may need to think about how to decompose the function into multiple template functions).
8. You are not allowed to use other functions which does not appear in the NPU operation template.


Please provide the transformed source code files in the same format as the input, with the following structure:

Please provide the output format as following template:
{self.output_templates}

Return only the JSON response, no additional text.
"""
        return prompt

    def transform_with_llm(self, input_data: Dict[str, Any]) -> Dict[str, Any]:
        """Transform source code using LLM."""
        prompt = self._create_prompt(input_data)

        try:
            # Call LLM using litellm
            response = completion(
                model="deepseek/deepseek-chat",  # Using DeepSeek-R1 model
                messages=[
                    {
                        "role": "system",
                        "content": "You are a code transformation expert specializing in NPU coprocessor integration.",
                    },
                    {"role": "user", "content": prompt},
                ],
                temperature=0.1,
                max_tokens=8192,
            )

            # Extract the response content
            response_content = response.choices[0].message.content.strip()

            # Try to parse JSON from the response
            try:
                # Remove any markdown code blocks if present
                if response_content.startswith("```json"):
                    response_content = response_content[7:]
                if response_content.endswith("```"):
                    response_content = response_content[:-3]

                transformed_data = json.loads(response_content)
                return transformed_data

            except json.JSONDecodeError as e:
                print(f"Error parsing LLM response as JSON: {e}")
                print(f"Response content: {response_content}")
                raise RuntimeError("Error parsing LLM response as JSON")

        except Exception as e:
            print(f"Error calling LLM: {e}")
            raise RuntimeError("Error calling LLM")


def extract_c_code_from_output(output_file: str, output_dir: str = "output") -> None:
    """Extract main_transformed.c code from output JSON and write to .c file."""
    try:
        # Read the output JSON file
        with open(output_file, "r", encoding="utf-8") as f:
            output_data = json.load(f)

        # Extract main_transformed.c content
        if (
            "transformed_source" in output_data
            and "main_transformed.c" in output_data["transformed_source"]
        ):
            c_code = output_data["transformed_source"]["main_transformed.c"]["content"]

            # Generate .c filename
            output_filename = Path(output_file).stem.replace("_output", "")
            c_file = os.path.join(output_dir, f"{output_filename}.c")

            # Write C code to file
            with open(c_file, "w", encoding="utf-8") as f:
                f.write(c_code)
            print(f"C code written to {c_file}")
        else:
            print(f"No main_transformed.c found in {output_file}")

    except Exception as e:
        print(f"Error extracting C code from {output_file}: {e}")


def process_input_file(input_file: str, output_dir: str = "output") -> None:
    """Process a single input file and generate output."""
    transformer = NPUTransformer()

    # Read input file
    try:
        with open(input_file, "r", encoding="utf-8") as f:
            input_data = json.load(f)
    except Exception as e:
        print(f"Error reading input file {input_file}: {e}")
        return

    # Transform with LLM
    print(f"Processing {input_file}...")
    transformed_data = transformer.transform_with_llm(input_data)

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Generate output filename
    input_filename = Path(input_file).stem
    output_file = os.path.join(output_dir, f"{input_filename}_output.json")

    # Write output
    try:
        with open(output_file, "w", encoding="utf-8") as f:
            json.dump(transformed_data, f, indent=4, ensure_ascii=False)
        print(f"Output written to {output_file}")

        # Extract and write C code
        extract_c_code_from_output(output_file, output_dir)

    except Exception as e:
        print(f"Error writing output file {output_file}: {e}")


def main():
    """Main function to process input files."""
    input_dir = "input"

    # Check if input directory exists
    if not os.path.exists(input_dir):
        print(f"Input directory {input_dir} does not exist.")
        return

    # Create timestamped output directory
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output_dir = f"output_{timestamp}"
    print(f"Output will be saved to: {output_dir}")

    # Process all JSON files in input directory
    input_files = [f for f in os.listdir(input_dir) if f.endswith(".json")]

    # Sort input files in natural order (so test_1_gemm comes before test_10_gelu)
    def natural_sort_key(filename):
        import re

        # Split the filename into parts: text, number, text, number, etc.
        parts = re.split(r"(\d+)", filename)
        # Convert number parts to integers for proper numeric sorting
        return [int(part) if part.isdigit() else part.lower() for part in parts]

    input_files.sort(key=natural_sort_key)

    if not input_files:
        print(f"No JSON files found in {input_dir}")
        return

    print(f"Found {len(input_files)} input files to process:")
    for input_file in input_files:
        print(f"  - {input_file}")

    # Process each file
    for input_file in input_files:
        input_path = os.path.join(input_dir, input_file)
        process_input_file(input_path, output_dir)

    print("Processing complete!")


def extract_c_from_existing_outputs(output_dir: str = "output") -> None:
    """Extract C code from all existing output JSON files."""
    if not os.path.exists(output_dir):
        print(f"Output directory {output_dir} does not exist.")
        return

    output_files = [f for f in os.listdir(output_dir) if f.endswith("_output.json")]

    if not output_files:
        print(f"No output JSON files found in {output_dir}")
        return

    print(f"Found {len(output_files)} output files to extract C code from:")
    for output_file in output_files:
        print(f"  - {output_file}")

    for output_file in output_files:
        output_path = os.path.join(output_dir, output_file)
        extract_c_code_from_output(output_path, output_dir)

    print("C code extraction complete!")


if __name__ == "__main__":
    main()
