#include <iostream>
#include <string>
#include <opencv2/core.hpp>

namespace {

void printUsage() {
    std::cout << "CrackInspector v0.1.0 (OpenCV " << CV_VERSION << ")\n"
              << "Usage:\n"
              << "  crack_inspector --help       Show this help message\n"
              << "  crack_inspector --version    Show version information\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        printUsage();
        return 0;
    }

    const std::string arg = argv[1];
    if (arg == "--version" || arg == "-v") {
        std::cout << "CrackInspector v0.1.0 | OpenCV " << CV_VERSION << std::endl;
        return 0;
    }

    printUsage();
    return 0;
}
