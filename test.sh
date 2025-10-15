export PYTHONPATH=`pwd`/build/lib.linux-x86_64-cpython-39/:$PYTHONPATH

# compute-sanitizer python3 tests/test_flash_mla.py

python3 tests/test_flash_mla.py
