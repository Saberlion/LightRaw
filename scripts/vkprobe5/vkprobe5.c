// vkprobe5.c — standalone reproduction of the Vulkan call sequence wgpu 31.0.1
// issues on OpenHarmony while creating its processing device, with the
// descriptor-set-layout call that crashes RapidRAW on Maleoon 916 B312 as the
// only variable.
//
// usage: vkprobe5 [gles+][first+]<variant> | vkprobe5 [gles+]steps=<s1>,<s2>,...
//
//   steps= runs the listed steps on a fresh device, in order, nothing else:
//     DSL create infos (all with bindingCount=0):
//       plain                  VkDescriptorSetLayoutCreateInfo::default()
//       dangling_pbindings     pBindings=dangling, no pNext
//       pnext_null_ptrs        pNext=BindingFlagsCreateInfoEXT{0,NULL}, pBindings=NULL
//       pnext_dangling_flags   pNext=BindingFlagsCreateInfoEXT{0,dangling}, pBindings=NULL
//       exact                  wgpu-core's empty BGL: pNext{0,dangling} + pBindings=dangling
//       null_both              sanitized: pNext{0,NULL} + pBindings=NULL (= pnext_null_ptrs)
//       ubo                    1 UBO binding (non-empty control)
//     other wgpu start-up calls:
//       queue                  vkGetDeviceQueue
//       semb                   binary semaphore (RelaySemaphores)
//       semt                   timeline semaphore (wgpu-hal device fence)
//       buf                    vkCreateBuffer (zero buffer) only
//       bufmem                 vkCreateBuffer + vkAllocateMemory + vkBindBufferMemory
//       alloc                  vkAllocateMemory only (VKPROBE5_ALLOC_MB, default 0.25)
//       sleepN                 sleep N milliseconds (N decimal)
//
//   Crash site in the app: vkCreateDescriptorSetLayout(exact) inside wgpu-core
//   Device::new. wgpu-hal has already created one `plain` layout (device_from_raw).
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <vulkan/vulkan.h>

static const char *g_mode = "?";
#define STEP(...)                                 \
    do {                                          \
        printf("[%s] ", g_mode);                  \
        printf(__VA_ARGS__);                      \
        printf("\n");                             \
        fflush(stdout);                           \
    } while (0)
#define VKTRY(expr)                                                        \
    do {                                                                   \
        VkResult _r = (expr);                                              \
        if (_r != VK_SUCCESS) {                                            \
            STEP("FAIL %s -> VkResult=%d", #expr, _r);                     \
            return 2;                                                      \
        }                                                                  \
    } while (0)

/* Rust: Vec::<T>::new().as_ptr() == NonNull::dangling() == align_of::<T>(). */
#define RUST_EMPTY_VEC_PTR(T) ((const void *)(uintptr_t)_Alignof(T))

static PFN_vkGetDeviceProcAddr g_gdpa;
static PFN_vkGetPhysicalDeviceMemoryProperties g_memProps;
static VkPhysicalDevice g_phys;

static int name_in(const char *name, char **list, uint32_t n) {
    for (uint32_t i = 0; i < n; i++)
        if (!strcmp(name, list[i]))
            return 1;
    return 0;
}

/* Optional GLES prefix: dlopen libEGL/libGLESv3, make a GLES3 context current. */
static int gles_up(void) {
    void *egl = dlopen("libEGL.so", RTLD_NOW);
    void *gles = dlopen("libGLESv3.so", RTLD_NOW);
    if (!egl || !gles) {
        STEP("gles: dlopen failed egl=%p gles=%p (%s)", egl, gles, dlerror());
        return 0;
    }
    void *(*pGetDisplay)(void *) = dlsym(egl, "eglGetDisplay");
    unsigned (*pInitialize)(void *, int *, int *) = dlsym(egl, "eglInitialize");
    unsigned (*pChooseConfig)(void *, const int *, void *, int, int *) = dlsym(egl, "eglChooseConfig");
    void *(*pCreatePbufferSurface)(void *, void *, const int *) = dlsym(egl, "eglCreatePbufferSurface");
    void *(*pCreateContext)(void *, void *, void *, const int *) = dlsym(egl, "eglCreateContext");
    unsigned (*pMakeCurrent)(void *, void *, void *, void *) = dlsym(egl, "eglMakeCurrent");
    const unsigned char *(*pGetString)(unsigned) = dlsym(gles, "glGetString");
    if (!pGetDisplay || !pInitialize || !pChooseConfig || !pCreatePbufferSurface || !pCreateContext ||
        !pMakeCurrent || !pGetString) {
        STEP("gles: dlsym failed: %s", dlerror());
        return 0;
    }
    void *dpy = pGetDisplay(NULL);
    int maj = 0, min = 0;
    if (!dpy || !pInitialize(dpy, &maj, &min)) {
        STEP("gles: eglGetDisplay/eglInitialize failed");
        return 0;
    }
    const int cfg_attrs[] = {0x3033, 0x1, /* EGL_SURFACE_TYPE = PBUFFER */
                             0x3040, 0x40, /* EGL_RENDERABLE_TYPE = ES3_BIT */
                             0x3024, 8, 0x3023, 8, 0x3022, 8, /* RGB 888 */
                             0x3021, 8, 0x3038}; /* EGL_DEPTH_SIZE 0 */
    void *cfg = NULL;
    int ncfg = 0;
    if (!pChooseConfig(dpy, cfg_attrs, &cfg, 1, &ncfg) || ncfg < 1) {
        STEP("gles: eglChooseConfig failed n=%d", ncfg);
        return 0;
    }
    const int pb_attrs[] = {0x3057, 64, 0x3056, 64, 0x3038}; /* WIDTH/HEIGHT */
    void *surf = pCreatePbufferSurface(dpy, cfg, pb_attrs);
    const int ctx_attrs[] = {0x3098, 3, 0x3038}; /* EGL_CONTEXT_CLIENT_VERSION = 3 */
    void *ctx = pCreateContext(dpy, cfg, NULL, ctx_attrs);
    if (!surf || !ctx || !pMakeCurrent(dpy, surf, surf, ctx)) {
        STEP("gles: surface=%p ctx=%p makeCurrent failed", surf, ctx);
        return 0;
    }
    STEP("gles: context current, EGL %d.%d, GL_VERSION=%s GL_RENDERER=%s", maj, min,
         (const char *)pGetString(0x1F02), (const char *)pGetString(0x1F01));
    return 1;
}

/* One vkCreateDescriptorSetLayout with the requested shape. Returns 0 on
 * success, 1 on a Vulkan error, -1 on an unknown variant. */
static int make_dsl(VkDevice dev, const char *variant) {
    PFN_vkCreateDescriptorSetLayout create =
        (PFN_vkCreateDescriptorSetLayout)g_gdpa(dev, "vkCreateDescriptorSetLayout");
    VkDescriptorSetLayoutCreateInfo info;
    memset(&info, 0, sizeof info);
    info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
    VkDescriptorSetLayoutBindingFlagsCreateInfoEXT flags_info;
    memset(&flags_info, 0, sizeof flags_info);
    VkDescriptorSetLayoutBinding binding;
    memset(&binding, 0, sizeof binding);
    VkDescriptorBindingFlags bflags[1] = {0};

    if (!strcmp(variant, "plain")) {
        /* default(): pNext=NULL, pBindings=NULL */
    } else if (!strcmp(variant, "dangling_pbindings")) {
        info.pBindings = (const VkDescriptorSetLayoutBinding *)RUST_EMPTY_VEC_PTR(VkDescriptorSetLayoutBinding);
    } else if (!strcmp(variant, "pnext_null_ptrs") || !strcmp(variant, "null_both") ||
               !strcmp(variant, "pnext_dangling_flags") || !strcmp(variant, "exact")) {
        flags_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO_EXT;
        if (!strcmp(variant, "pnext_dangling_flags") || !strcmp(variant, "exact"))
            flags_info.pBindingFlags = (const VkDescriptorBindingFlags *)RUST_EMPTY_VEC_PTR(VkDescriptorBindingFlags);
        info.pNext = &flags_info;
        if (!strcmp(variant, "exact"))
            info.pBindings = (const VkDescriptorSetLayoutBinding *)RUST_EMPTY_VEC_PTR(VkDescriptorSetLayoutBinding);
    } else if (!strcmp(variant, "ubo")) {
        binding.binding = 0;
        binding.descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
        binding.descriptorCount = 1;
        binding.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
        flags_info.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_BINDING_FLAGS_CREATE_INFO_EXT;
        flags_info.bindingCount = 1;
        flags_info.pBindingFlags = bflags;
        info.pNext = &flags_info;
        info.bindingCount = 1;
        info.pBindings = &binding;
    } else {
        return -1;
    }
    VkDescriptorSetLayout dsl = VK_NULL_HANDLE;
    STEP("vkCreateDescriptorSetLayout(%s): pNext=%p pBindingFlags=%p pBindings=%p bindingCount=%u", variant,
         (const void *)info.pNext,
         info.pNext ? (const void *)((const VkDescriptorSetLayoutBindingFlagsCreateInfoEXT *)info.pNext)->pBindingFlags
                    : NULL,
         (const void *)info.pBindings, info.bindingCount);
    VkResult r = create(dev, &info, NULL, &dsl);
    STEP("  -> VkResult=%d layout=%llu", r, (unsigned long long)dsl);
    return r == VK_SUCCESS ? 0 : 1;
}

static int run_step(VkDevice dev, const char *s) {
#define DPA(n) (PFN_##n)g_gdpa(dev, #n)
    if (!strncmp(s, "sleep", 5))
        return usleep(1000u * (unsigned)atoi(s + 5)), 0;
    if (!strcmp(s, "queue")) {
        VkQueue q = VK_NULL_HANDLE;
        ((PFN_vkGetDeviceQueue)DPA(vkGetDeviceQueue))(dev, 0, 0, &q);
        STEP("vkGetDeviceQueue -> %p", (void *)q);
        return 0;
    }
    if (!strcmp(s, "semb") || !strcmp(s, "semt")) {
        VkSemaphoreTypeCreateInfo ti = {VK_STRUCTURE_TYPE_SEMAPHORE_TYPE_CREATE_INFO};
        ti.semaphoreType = VK_SEMAPHORE_TYPE_TIMELINE;
        VkSemaphoreCreateInfo ci = {VK_STRUCTURE_TYPE_SEMAPHORE_CREATE_INFO};
        if (!strcmp(s, "semt"))
            ci.pNext = &ti;
        VkSemaphore sem = VK_NULL_HANDLE;
        VKTRY(((PFN_vkCreateSemaphore)DPA(vkCreateSemaphore))(dev, &ci, NULL, &sem));
        STEP("%s semaphore created", s);
        return 0;
    }
    if (!strcmp(s, "buf") || !strcmp(s, "bufmem") || !strcmp(s, "alloc")) {
        VkDeviceSize size = 0x40000;
        if (getenv("VKPROBE5_ALLOC_MB"))
            size = (VkDeviceSize)atoi(getenv("VKPROBE5_ALLOC_MB")) << 20;
        VkBuffer buf = VK_NULL_HANDLE;
        if (strcmp(s, "alloc")) {
            VkBufferCreateInfo bci = {VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO};
            bci.size = size;
            bci.usage = VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
            VKTRY(((PFN_vkCreateBuffer)DPA(vkCreateBuffer))(dev, &bci, NULL, &buf));
            STEP("vkCreateBuffer -> %llu", (unsigned long long)buf);
            if (!strcmp(s, "buf"))
                return 0;
            VkMemoryRequirements reqs;
            ((PFN_vkGetBufferMemoryRequirements)DPA(vkGetBufferMemoryRequirements))(dev, buf, &reqs);
            size = reqs.size;
        }
        VkPhysicalDeviceMemoryProperties mp;
        g_memProps(g_phys, &mp);
        uint32_t type = 0;
        for (uint32_t i = 0; i < mp.memoryTypeCount; i++)
            if (mp.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
                type = i;
        VkMemoryAllocateInfo mai = {VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO};
        mai.allocationSize = size;
        mai.memoryTypeIndex = type;
        VkDeviceMemory mem = VK_NULL_HANDLE;
        VKTRY(((PFN_vkAllocateMemory)DPA(vkAllocateMemory))(dev, &mai, NULL, &mem));
        STEP("vkAllocateMemory size=%llu type=%u -> %llu", (unsigned long long)size, type, (unsigned long long)mem);
        if (strcmp(s, "alloc"))
            VKTRY(((PFN_vkBindBufferMemory)DPA(vkBindBufferMemory))(dev, buf, mem, 0));
        return 0;
    }
    return make_dsl(dev, s);
}

int main(int argc, char **argv) {
    const char *arg = argc > 1 ? argv[1] : "exact";
    int want_gles = 0;
    int only = 0;
    char steps[24][32];
    int nsteps = 0;
    if (!strncmp(arg, "gles+", 5)) {
        want_gles = 1;
        arg += 5;
    }
    if (!strncmp(arg, "steps=", 6)) {
        char *list = strdup(arg + 6);
        for (char *tok = strtok(list, ","); tok && nsteps < 24; tok = strtok(NULL, ","))
            snprintf(steps[nsteps++], sizeof steps[0], "%s", tok);
        free(list);
    } else {
        if (!strncmp(arg, "first+", 6)) {
            /* the variant is the very first DSL on the device; stop right after it */
            only = 1;
            arg += 6;
        }
        /* wgpu's start-up order: hal's default layout, relay semaphore, device
         * fence (timeline), zero buffer, then wgpu-core's empty bind group layout. */
        static const char *app[] = {"plain", "semb", "semt", "bufmem"};
        for (size_t i = 0; i < (only ? 0 : sizeof app / sizeof *app); i++)
            snprintf(steps[nsteps++], sizeof steps[0], "%s", app[i]);
        snprintf(steps[nsteps++], sizeof steps[0], "%s", arg);
    }
    g_mode = argc > 1 ? argv[1] : "exact";

    STEP("START pid=%d uid=%d", (int)getpid(), (int)getuid());
    if (want_gles && !gles_up())
        return 3;

    void *vulkan = dlopen("libvulkan.so", RTLD_NOW);
    if (!vulkan) {
        STEP("dlopen libvulkan.so failed: %s", dlerror());
        return 1;
    }
    PFN_vkGetInstanceProcAddr gipa = (PFN_vkGetInstanceProcAddr)dlsym(vulkan, "vkGetInstanceProcAddr");
    PFN_vkEnumerateInstanceExtensionProperties enumInstExt =
        (PFN_vkEnumerateInstanceExtensionProperties)gipa(VK_NULL_HANDLE, "vkEnumerateInstanceExtensionProperties");
    PFN_vkCreateInstance createInstance = (PFN_vkCreateInstance)gipa(VK_NULL_HANDLE, "vkCreateInstance");

    uint32_t next = 0;
    enumInstExt(NULL, &next, NULL);
    VkExtensionProperties *exts = calloc(next ? next : 1, sizeof *exts);
    enumInstExt(NULL, &next, exts);
    char **names = calloc(next ? next : 1, sizeof *names);
    for (uint32_t i = 0; i < next; i++)
        names[i] = exts[i].extensionName;
    const char *inst_want[] = {"VK_KHR_surface", "VK_EXT_swapchain_colorspace",
                               "VK_KHR_get_physical_device_properties2", "VK_OHOS_surface"};
    const char *inst_use[4] = {0};
    uint32_t inst_n = 0;
    for (size_t i = 0; i < sizeof inst_want / sizeof *inst_want; i++)
        if (name_in(inst_want[i], names, next))
            inst_use[inst_n++] = inst_want[i];
    STEP("instance extensions available=%u using=%u", next, inst_n);

    VkApplicationInfo app = {VK_STRUCTURE_TYPE_APPLICATION_INFO};
    app.apiVersion = VK_API_VERSION_1_3;
    VkInstanceCreateInfo ici = {VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO};
    ici.pApplicationInfo = &app;
    ici.enabledExtensionCount = inst_n;
    ici.ppEnabledExtensionNames = inst_use;
    VkInstance inst = VK_NULL_HANDLE;
    VKTRY(createInstance(&ici, NULL, &inst));
    STEP("instance created");

#define GPA(n) (PFN_##n)gipa(inst, #n)
    PFN_vkGetDeviceProcAddr gdpa = GPA(vkGetDeviceProcAddr);
    g_gdpa = gdpa;
    PFN_vkEnumeratePhysicalDevices enumPhys = GPA(vkEnumeratePhysicalDevices);
    PFN_vkGetPhysicalDeviceQueueFamilyProperties queueProps = GPA(vkGetPhysicalDeviceQueueFamilyProperties);
    PFN_vkGetPhysicalDeviceProperties physProps = GPA(vkGetPhysicalDeviceProperties);
    PFN_vkGetPhysicalDeviceFeatures2 feats2 = GPA(vkGetPhysicalDeviceFeatures2);
    g_memProps = GPA(vkGetPhysicalDeviceMemoryProperties);
    PFN_vkEnumerateDeviceExtensionProperties enumDevExt = GPA(vkEnumerateDeviceExtensionProperties);
    PFN_vkCreateDevice createDevice = GPA(vkCreateDevice);

    uint32_t nphys = 0;
    VKTRY(enumPhys(inst, &nphys, NULL));
    VkPhysicalDevice *phys = calloc(nphys, sizeof *phys);
    VKTRY(enumPhys(inst, &nphys, phys));
    g_phys = phys[0];
    VkPhysicalDeviceProperties props;
    physProps(phys[0], &props);
    STEP("physical device 0/%u: %s api=%u.%u.%u vendor=0x%x device=0x%x", nphys, props.deviceName,
         VK_VERSION_MAJOR(props.apiVersion), VK_VERSION_MINOR(props.apiVersion), VK_VERSION_PATCH(props.apiVersion),
         props.vendorID, props.deviceID);

    uint32_t nq = 0;
    queueProps(phys[0], &nq, NULL);
    VkQueueFamilyProperties *q = calloc(nq, sizeof *q);
    queueProps(phys[0], &nq, q);
    uint32_t family = 0;
    for (uint32_t i = 0; i < nq; i++) {
        if ((q[i].queueFlags & (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) ==
            (VK_QUEUE_GRAPHICS_BIT | VK_QUEUE_COMPUTE_BIT)) {
            family = i;
            break;
        }
    }
    STEP("queue families=%u using=%u flags=0x%x", nq, family, q[family].queueFlags);

    uint32_t nde = 0;
    enumDevExt(phys[0], NULL, &nde, NULL);
    VkExtensionProperties *dexts = calloc(nde ? nde : 1, sizeof *dexts);
    enumDevExt(phys[0], NULL, &nde, dexts);
    char **dnames = calloc(nde ? nde : 1, sizeof *dnames);
    for (uint32_t i = 0; i < nde; i++)
        dnames[i] = dexts[i].extensionName;
    const char *dev_want[] = {VK_KHR_SWAPCHAIN_EXTENSION_NAME, "VK_KHR_incremental_present",
                              VK_KHR_EXTERNAL_MEMORY_FD_EXTENSION_NAME};
    const char *dev_use[3] = {0};
    uint32_t dev_n = 0;
    for (size_t i = 0; i < sizeof dev_want / sizeof *dev_want; i++)
        if (name_in(dev_want[i], dnames, nde))
            dev_use[dev_n++] = dev_want[i];
    STEP("device extensions available=%u using=%u", nde, dev_n);

    /* Features: enable what the device supports, the way wgpu-hal does. */
    VkPhysicalDeviceVulkan12Features sup12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    VkPhysicalDeviceVulkan11Features sup11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &sup12};
    VkPhysicalDeviceFeatures2 supf = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &sup11};
    feats2(phys[0], &supf);
    int timeline = sup12.timelineSemaphore == VK_TRUE;
    VkPhysicalDeviceVulkan12Features f12 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_2_FEATURES};
    f12.timelineSemaphore = sup12.timelineSemaphore;
    f12.shaderFloat16 = sup12.shaderFloat16;
    f12.shaderInt8 = sup12.shaderInt8;
    f12.vulkanMemoryModel = sup12.vulkanMemoryModel;
    VkPhysicalDeviceVulkan11Features f11 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_VULKAN_1_1_FEATURES, &f12};
    f11.multiview = sup11.multiview;
    f11.samplerYcbcrConversion = sup11.samplerYcbcrConversion;
    f11.shaderDrawParameters = sup11.shaderDrawParameters;
    VkPhysicalDeviceFeatures2 f2 = {VK_STRUCTURE_TYPE_PHYSICAL_DEVICE_FEATURES_2, &f11};
    f2.features.robustBufferAccess = supf.features.robustBufferAccess;
    STEP("features requested: timeline=%d f16=%d int8=%d memModel=%d multiview=%d ycbcr=%d drawParams=%d robust=%d",
         f12.timelineSemaphore, f12.shaderFloat16, f12.shaderInt8, f12.vulkanMemoryModel, f11.multiview,
         f11.samplerYcbcrConversion, f11.shaderDrawParameters, f2.features.robustBufferAccess);

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qci = {VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO};
    qci.queueFamilyIndex = family;
    qci.queueCount = 1;
    qci.pQueuePriorities = &prio;
    VkDeviceCreateInfo dci = {VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO};
    dci.queueCreateInfoCount = 1;
    dci.pQueueCreateInfos = &qci;
    dci.enabledExtensionCount = dev_n;
    dci.ppEnabledExtensionNames = dev_use;
    dci.pNext = &f2;
    VkDevice dev = VK_NULL_HANDLE;
    VKTRY(createDevice(phys[0], &dci, NULL, &dev));
    STEP("device created");

    for (int i = 0; i < nsteps; i++) {
        g_mode = steps[i];
        int r = run_step(dev, steps[i]);
        if (r == 2)
            return 2;
    }
    STEP("DONE");
    return 0;
}
