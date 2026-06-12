// Helper library providing sc_main for SystemC shared library linkage.
// Must be loaded with RTLD_GLOBAL before the _core extension is imported.
extern "C" int sc_main(int argc, char* argv[]) {
    (void)argc;
    (void)argv;
    return 0;
}
