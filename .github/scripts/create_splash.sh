#! /bin/sh
# ---------------------------------------------
# Input:  ./images/splash/*
# Output: ./images/splash_with_version.webp
# ---------------------------------------------

# --- check imagemagick version ---
echo "------ ImageMagick version info --------------------------------------------"
magick identify -version
echo "----------------------------------------------------------------------------"

# --- argument handling ---
DISPLAY_VERSION="$1"  # e.g. "v0.1.10" or "v0.1.11-dev"

# --- create splash without version info ---
if [ ! -f ./images/splash/_splash_without_version.png ]; then

  # blending black border with top of splash image - to make top text more readable
  magick -size 4864x2304 xc:none \
         -fill black -draw "rectangle 0,0 4864,120" \
         -channel RGBA -blur 0x60 \
         "./images/_mask.mpc"
  magick "./images/splash/splash.png" "./images/_mask.mpc" -compose over -composite "./images/_splash_blended.mpc"

  # add top text
  magick -pointsize 98 -background transparent \
         -font "./images/splash/google_fonts_montserrat_bold.ttf" -fill "#ffffff" label:"S" \
         -font "./images/splash/google_fonts_montserrat_regular.ttf" -fill "#bbbbbb" label:"ystematic " \
         -font "./images/splash/google_fonts_montserrat_bold.ttf" -fill "#ffffff" label:"N" \
         -font "./images/splash/google_fonts_montserrat_regular.ttf" -fill "#bbbbbb" label:"umerical " \
         -font "./images/splash/google_fonts_montserrat_bold.ttf" -fill "#ffffff" label:"U" \
         -font "./images/splash/google_fonts_montserrat_regular.ttf" -fill "#bbbbbb" label:"nivariate " \
         -font "./images/splash/google_fonts_montserrat_bold.ttf" -fill "#ffffff" label:"F" \
         -font "./images/splash/google_fonts_montserrat_regular.ttf" -fill "#bbbbbb" label:"ull-" \
         -font "./images/splash/google_fonts_montserrat_bold.ttf" -fill "#ffffff" label:"F" \
         -font "./images/splash/google_fonts_montserrat_regular.ttf" -fill "#bbbbbb" label:"unction ana" \
         -font "./images/splash/google_fonts_montserrat_bold.ttf" -fill "#ffffff" label:"L" \
         -font "./images/splash/google_fonts_montserrat_regular.ttf" -fill "#bbbbbb" label:"ysis for " \
         -font "./images/splash/google_fonts_montserrat_bold.ttf" -fill "#ffffff" label:"E" \
         -font "./images/splash/google_fonts_montserrat_regular.ttf" -fill "#bbbbbb" label:"stablishing " \
         -font "./images/splash/google_fonts_montserrat_bold.ttf" -fill "#ffffff" label:"D" \
         -font "./images/splash/google_fonts_montserrat_regular.ttf" -fill "#bbbbbb" label:"ifficulty of root-finding" \
         +append "./images/_header.mpc"
  magick "./images/_splash_blended.mpc" "./images/_header.mpc" -gravity North -geometry +0+5 -composite "./images/_temp.mpc"

  # add tagline and description at the bottom left
  magick "./images/_temp.mpc" -gravity NorthWest -fill "#ffffff" \
         -font "./images/splash/google_fonts_montserrat_bold.ttf" -pointsize 134 \
         -annotate +256+1568 "Some roots are harder" \
         -annotate +256+1734 "to dig up than others" \
         -font "./images/splash/google_fonts_montserrat_regular.ttf" -pointsize 93 \
         -annotate +256+1965 "Snuffled samples a function and scores" \
         -annotate +256+2086 "what makes its roots hard to find." \
         "./images/splash/_splash_without_version.png"

fi

# --- add version info ---
# the shadow behind the version is a blurred, partly transparent copy of the version text,
# so that it looks like the shadow of the logo in splash.png
magick "./images/splash/_splash_without_version.png" \
       \( -size 4864x2304 xc:none -font "./images/splash/google_fonts_montserrat_bold.ttf" -pointsize 128 \
          -gravity West -fill "black" -annotate +262-304 "${DISPLAY_VERSION}" \
          -blur 0x16 -channel A -evaluate multiply 0.8 +channel \) \
       -gravity NorthWest -composite \
       -font "./images/splash/google_fonts_montserrat_bold.ttf" -pointsize 128 \
       -gravity West -fill "white" -annotate +256-314 "${DISPLAY_VERSION}" \
       -quality 90 -define webp:lossless=false "./images/splash_with_version.webp"

# --- clean up ---
# use -f, because rm fails without it when there are no temporary files: the script creates none
# when _splash_without_version.png already exists
echo "Cleaning up..."
rm -f ./images/*.mpc
rm -f ./images/*.cache
