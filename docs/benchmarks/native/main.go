package main

/*
#cgo LDFLAGS: ${SRCDIR}/probe.o -ldl
void setup(void);
void one(void);
void finish(void);
*/
import "C"
import (
	"fmt"
	"os"
	"runtime"
	"strings"
)

func main() {
	C.setup()
	for i := 0; i < 175; i++ {
		C.one()
	}
	runtime.GC()
	C.finish()
	b, err := os.ReadFile("/proc/self/status")
	if err != nil {
		panic(err)
	}
	for _, s := range strings.Split(string(b), "\n") {
		if strings.HasPrefix(s, "VmRSS") || strings.HasPrefix(s, "VmHWM") {
			fmt.Println(s)
		}
	}
}
