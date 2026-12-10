# PlatformIO does not pick up ESP-DL's prebuilt model loader (add_prebuilt_library in the component's
# CMakeLists.txt), so add it to the link line here.
Import("env")
import os

lib_dir = os.path.join(env.subst("$PROJECT_DIR"), "managed_components", "espressif__esp-dl",
                       "fbs_loader", "lib", "esp32s3")
env.Append(LIBPATH=[lib_dir], LIBS=["fbs_model"])
