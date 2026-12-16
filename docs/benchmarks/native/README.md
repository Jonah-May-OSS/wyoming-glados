# Replaying the p2 inference memory probe

Use a disposable Linux amd64 container with a prepared 2.3.0 p2 model and
both engine files under /data. Use only trusted inputs and a private /tmp.
Build on compatible Linux with the three ONNX Runtime 1.32.0 session headers
(onnxruntime_c_api.h, onnxruntime_ep_c_api.h and onnxruntime_error_code.h)
alongside probe.c. Both native clients link the same object.

```sh
gcc -O2 -fPIC -c probe.c -o probe.o
go build -ldflags '-s -w' -o goprobe main.go
rustc -O -C strip=symbols -C link-arg=probe.o -l dl main.rs -o rustprobe
```

Copy both binaries and feeds.py into /tmp. From the application root with
the release virtual environment active, run the Python trial first to write
the five feeds and provider settings. Record engine hashes before and after.

```sh
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.12/site-packages/onnxruntime/capi:${LD_LIBRARY_PATH:-}"
find /data -name '*.engine' -exec sha256sum {} + > /tmp/engines.sha256
for trial in python goprobe rustprobe rustprobe goprobe python goprobe python rustprobe; do
    echo "$trial"
    if [ "$trial" = python ]; then
        PYTHONPATH=. python /tmp/feeds.py
    else
        "/tmp/$trial"
    fi
done
PROBE_PROFILE=1 /tmp/rustprobe
sha256sum -c /tmp/engines.sha256
```

Divide Linux status values by 1024 for MiB. Take the median of each set
of three fresh processes. Inspect the separate profile for provider and
node counts. See [results and limitations](../../language-evaluation.md).
